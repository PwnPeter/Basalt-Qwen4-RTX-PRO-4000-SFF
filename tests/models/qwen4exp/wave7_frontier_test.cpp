// tests/models/qwen4exp/wave7_frontier_test.cpp - host CPU unit tests of the SSD expert tier's Wave 7 policies:
//   1. `HotExpertStickiness::swap_budget` and `direct_round`: the SSD cap bounds a round's share, a saturated round catches
//      up from it, and a round that copies nothing back lands in the next window.
//   2. `hold_ram_experts` + `SwapRanker`: with no free RAM place the round's swaps go to the SSD's experts.
//   3. `PromotionRing`: batched reads through two halves, no slot read into under its upload, copies queued in order.
//   4. `aim_loan_return`: a prompt's loan comes back to the SSD experts the prompt routed to.
//   5. `drive_fed` and `prefetch_threads`: which prompts stream off the drive, and the reads their prefetch lane keeps in flight.
#include "models/qwen4exp/prefill/ssd_lookahead_policy.hpp"
#include "models/qwen4exp/serve/hot_expert_stickiness.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"
#include "models/qwen4exp/serve/promotion_ring.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace {

using namespace basalt::models::qwen4exp::serve;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void test_swap_budget() {
    constexpr uint64_t GiB = 1ull << 30;
    const auto is = [](HotExpertStickiness::SwapBudget b, size_t base, size_t cap) { return b.base == base && b.cap == cap; };
    HotExpertStickiness dual, moderate, uncapped;
    dual.configure(4, 85 * GiB);
    moderate.configure(4, 2 * GiB);
    uncapped.configure(4, 0);
    bool ram = true;
    for (const auto* s : {&dual, &moderate, &uncapped})
        ram = ram && is(s->swap_budget(13, 4, false, false), 13, 13) && is(s->swap_budget(13, 4, true, false), 13, 52);
    check(ram, "swap budget: the RAM tier's rounds do not depend on the reserve");
    check(is(uncapped.swap_budget(13, 4, false, true), 13, 13) && is(uncapped.swap_budget(13, 4, true, true), 13, 52),
          "swap budget: no reserve, no SSD cap");
    check(is(dual.swap_budget(13, 4, false, true), 4, 4) && is(moderate.swap_budget(13, 4, false, true), 8, 8),
          "swap budget: the SSD cap bounds an ordinary round");
    check(is(dual.swap_budget(13, 4, true, true), 4, 4) && is(moderate.swap_budget(13, 4, true, true), 8, 8),
          "swap budget: saturated dual-GPU/reserved SSD rounds remain strictly capped at max_ssd_swaps_");
    check(is(dual.swap_budget(2, 4, true, true), 2, 4) && is(dual.swap_budget(0, 4, true, true), 0, 0),
          "swap budget: a smaller --adapt-swaps stays bounded by max_ssd_swaps_");
    check(!uncapped.direct_round(false, 1, false) && !uncapped.direct_round(false, 0, false),
          "direct round: never on the RAM tier");
    check(!dual.direct_round(true, 4, false) && !moderate.direct_round(true, 8, false),
          "direct round: disabled under ram_reserve > 0 to protect NVMe thermals & dual-GPU bus");
    check(uncapped.direct_round(true, 13, false) && uncapped.direct_round(true, 0, false),
          "direct round: enabled for unconstrained single-GPU SSD rounds <= kMaxDirectSwaps");
    check(!uncapped.direct_round(true, 4, true) && !uncapped.direct_round(true, uncapped.swap_budget(96, 4, true, true).cap, false),
          "direct round: an exchange, or more than kMaxDirectSwaps, takes the three steps");
}

void test_hold_ram_experts() {
    // Experts 0-1 are in VRAM, 2-3 in RAM, 4-5 on the SSD; the RAM ones are routed most.
    const std::vector<int32_t> res = {0, 1, -1, -1, -1, -1}, profile = {0, 1, 2, 3, 4, 5};
    const std::vector<float> usage = {0.0f, 0.1f, 40.0f, 30.0f, 6.0f, 5.0f};
    const std::vector<uint8_t> on_file = {0, 0, 0, 0, 1, 1};
    SwapRanker ranker;
    std::vector<Swap> swaps;
    ranker.across({1, 6, usage, res, profile, {}, {}, on_file}, 2, 2, 2, swaps);
    check(swaps.size() == 2 && swaps[0].in == 2 && swaps[1].in == 3, "held RAM experts: ranked, they take the whole round");
    std::vector<uint8_t> held(3, 1);
    hold_ram_experts(res, on_file, held);
    check(held == std::vector<uint8_t>({0, 0, 1, 1, 0, 0}), "held RAM experts: neither VRAM nor SSD experts are held");
    ranker.across({1, 6, usage, res, profile, {}, held, on_file}, 2, 2, 2, swaps);
    check(swaps.size() == 2 && swaps[0].in == 4 && swaps[1].in == 5 && swaps[0].out == 0 && swaps[1].out == 1,
          "held RAM experts: the round goes to the SSD's");
}

// A device stream that runs nothing until it is drained: an upload sees what its slot holds by then.
struct LazyStream {
    struct Copy { size_t copy; int slot; };
    std::vector<int> slot = std::vector<int>(PromotionRing::kSlots, -1);
    std::vector<Copy> queued;
    std::vector<size_t> order, fenced = {0, 0};
    std::vector<int> landed;
    int reads = 0, widest = 0, drains = 0;
    bool one_file = true, in_half = true;

    void drain_to(size_t n) {
        for (; landed.size() < n; ) {
            const Copy& c = queued[landed.size()];
            landed.push_back(c.slot < 0 ? (int) c.copy : slot[(size_t) c.slot]);
        }
    }
    void run(const std::vector<int>& fds, bool fences = true) {
        PromotionRing::run(
            fds.size(), [&](size_t i) { return fds[i]; },
            [&](int fd, int first, const size_t* copies, int n) {
                ++reads;
                widest = std::max(widest, n);
                in_half = in_half && n > 0 && first % PromotionRing::kHalf == 0 && n <= PromotionRing::kHalf &&
                          first + n <= PromotionRing::kSlots;
                for (int k = 0; k < n; ++k) {
                    one_file = one_file && fds[copies[k]] == fd;
                    slot[(size_t) (first + k)] = (int) copies[k];
                }
            },
            [&](size_t i, int s) { order.push_back(i); queued.push_back({i, s}); },
            [&](int half) {
                fenced[(size_t) half] = queued.size();
                if (!fences) drain_to(queued.size());   // no event: the stream is drained instead
                return fences;
            },
            [&](int half) { ++drains; drain_to(fenced[(size_t) half]); });
        drain_to(queued.size());
    }
    bool exact(size_t n) const {
        std::vector<int> want(n);
        std::iota(want.begin(), want.end(), 0);
        return landed == want && order == std::vector<size_t>(want.begin(), want.end()) && one_file && in_half;
    }
};

void test_promotion_ring() {
    constexpr int H = PromotionRing::kHalf;
    {
        LazyStream s;
        s.run({});
        check(s.exact(0) && s.reads == 0 && s.drains == 0, "promotion ring: an empty round touches nothing");
    }
    {
        LazyStream s;
        s.run(std::vector<int>(4 * H, 7));
        check(s.exact(4 * H) && s.reads == 4 && s.widest == H && s.drains == 2,
              "promotion ring: a full round reads whole halves and waits only for the half it reuses");
    }
    {
        LazyStream s;
        s.run(std::vector<int>(3 * H, 7), /*fences=*/false);
        check(s.exact(3 * H) && s.drains == 0, "promotion ring: without a fence the drained half is free at once");
    }
    {
        LazyStream s;
        s.run(std::vector<int>(5, -1));
        check(s.exact(5) && s.reads == 0 && s.drains == 0, "promotion ring: RAM copies use no slot");
    }
    std::mt19937 rng(7);
    bool exact = true;
    for (int trial = 0; trial < 2000; ++trial) {
        std::vector<int> fds(rng() % 40);
        for (int& fd : fds) fd = (int) (rng() % 4) - 1;   // RAM, or one of three files
        std::sort(fds.begin(), fds.begin() + (std::ptrdiff_t) (trial % 2 ? fds.size() : 0));
        LazyStream s;
        s.run(fds, trial % 5 != 0);
        exact = exact && s.exact(fds.size());
    }
    check(exact, "promotion ring: every copy lands its own bytes, in order, over 2,000 random rounds");
}

void test_aim_loan_return() {
    const auto residents = [](const std::vector<LentEntry>& lent, std::vector<int32_t> res) {
        for (const auto& [e, slot] : lent) res[(size_t) e] = slot;
        return res;
    };
    // Experts 0-1 stay in VRAM. The loan took 2 (RAM copy) and 3-5 (SSD); 6-8 were on the SSD already and 9 in RAM.
    const std::vector<int32_t> res = {0, 1, -1, -1, -1, -1, -1, -1, -1, -1};
    const std::vector<uint8_t> on_file = {0, 0, 0, 1, 1, 1, 1, 1, 1, 0};
    const std::vector<int32_t> profile = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const std::vector<LentEntry> loan = {{5, 7}, {4, 6}, {3, 5}, {2, 4}};
    auto lent = loan;
    check(aim_loan_return(lent, {}, profile, res, on_file) == 0 && lent == loan, "aimed loan: no routing, the loan comes back as it went");
    check(aim_loan_return(lent, std::vector<uint32_t>(10, 3), profile, res, on_file) == 0 &&
              residents(lent, res) == residents(loan, res),
          "aimed loan: a tie keeps the former resident");
    lent = loan;
    //                                        0  1  2  3  4  5  6  7  8   9
    const std::vector<uint32_t> hist = {0, 0, 0, 5, 1, 2, 0, 9, 2, 50};
    check(aim_loan_return(lent, hist, profile, res, on_file) == 1, "aimed loan: one SSD expert was routed more than a lent one");
    check(residents(lent, res) == std::vector<int32_t>({0, 1, 4, 5, -1, 7, -1, 6, -1, -1}),
          "aimed loan: it takes the least-routed one's slot; the RAM-backed entry and the RAM expert stay");
    check(std::is_sorted(lent.begin(), lent.end()), "aimed loan: the reads are in file order");

    std::mt19937 rng(11);
    bool best = true, slots_kept = true, once = true, kept = true;
    for (int trial = 0; trial < 500; ++trial) {
        const int n = 64;
        std::vector<int32_t> r((size_t) n, -1), prof((size_t) n);
        std::vector<uint8_t> file((size_t) n);
        std::vector<uint32_t> h((size_t) n);
        std::vector<LentEntry> l;
        std::iota(prof.begin(), prof.end(), 0);
        std::shuffle(prof.begin(), prof.end(), rng);
        for (int e = 0; e < n; ++e) {
            const uint32_t kind = rng() % 4;   // resident, lent, or neither
            file[(size_t) e] = kind != 0 && rng() % 4 != 0;
            h[(size_t) e] = rng() % 3 ? rng() % 12 : 0;
            if (kind == 0) r[(size_t) e] = 1000 + e;
            if (kind == 1) l.emplace_back(e, e);
        }
        const auto before = l;
        std::vector<uint32_t> pool;   // what may come back in the SSD-backed slots
        size_t take = 0;
        for (int e = 0; e < n; ++e)
            if (r[(size_t) e] < 0 && file[(size_t) e]) pool.push_back(h[(size_t) e]);
        for (const auto& x : before) take += file[(size_t) x.first];
        std::sort(pool.rbegin(), pool.rend());
        const uint64_t want = std::accumulate(pool.begin(), pool.begin() + (std::ptrdiff_t) take, uint64_t{0});
        (void) aim_loan_return(l, h, prof, r, file);
        uint64_t got = 0;
        std::set<int32_t> experts, slots, old_slots;
        for (const auto& [e, s] : l) {
            if (file[(size_t) e]) got += h[(size_t) e];
            experts.insert(e);
            slots.insert(s);
            for (const auto& x : before) kept = kept && (x.first != e || x.second == s);
        }
        for (const auto& x : before) {
            old_slots.insert(x.second);
            kept = kept && (file[(size_t) x.first] || experts.count(x.first));
        }
        best = best && got == want;
        slots_kept = slots_kept && slots == old_slots && l.size() == before.size();
        once = once && experts.size() == l.size() &&
               std::none_of(experts.begin(), experts.end(), [&](int32_t e) { return r[(size_t) e] >= 0; });
    }
    check(best, "aimed loan: the slots come back with the most-routed SSD experts");
    check(slots_kept && once, "aimed loan: every lent slot comes back once, never to a resident expert");
    check(kept, "aimed loan: a former resident that stays keeps its slot");
}

void test_drive_fed() {
    const std::vector<int32_t> res = {0, 1, -1, -1, -1, -1};
    check(!drive_fed(res, {}) && !drive_fed({0, 1, 2}, {}), "drive-fed prompt: never without an expert on the SSD");
    check(!drive_fed(res, {0, 0, 0, 0, 1, 1}) && drive_fed(res, {0, 0, 0, 1, 1, 1}),
          "drive-fed prompt: the SSD holds most of the experts outside VRAM");
    // Resident experts also marked disk-backed (for eviction cost) must not falsely flip drive_fed on RAM-dominated misses.
    check(!drive_fed(res, {1, 1, 0, 0, 1, 1}) && drive_fed(res, {1, 1, 0, 1, 1, 1}),
          "drive-fed prompt: counts only non-resident experts even when resident victims are marked disk-backed");
    using basalt::prefill::prefetch_threads;
    check(prefetch_threads(16, true, 4, 2) == 4 && prefetch_threads(16, true, 8, 2) == 8 && prefetch_threads(3, true, 8, 2) == 3,
          "prefetch lane: a file read in flight for every thread the budget allows");
    check(prefetch_threads(16, false, 4, 8) == 2 && prefetch_threads(16, false, 4, 1) == 1 && prefetch_threads(16, true, 0, 2) == 1,
          "prefetch lane: RAM copies take two threads at most, and any job gets one");
}

}  // namespace

int main() {
    test_swap_budget();
    test_hold_ram_experts();
    test_promotion_ring();
    test_aim_loan_return();
    test_drive_fed();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

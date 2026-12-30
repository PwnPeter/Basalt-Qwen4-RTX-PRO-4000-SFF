// tests/models/qwen4exp/wave2_kernels_policy_test.cpp - CPU unit tests for Basalt Wave 2 policies:
// exclusive T <= 4096 zero-loan workspace sizing, 2-layer lookahead SSD expert staging & DirectFdTable,
// tier_rank SSD-miss 2.5x weighting & snapshot invalidation, and batch early dflash2 commit gating.
#include "models/qwen4exp/prefill/ssd_lookahead_policy.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void test_zero_loan_workspace_policy() {
    using namespace basalt::models::qwen4exp::serve;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    // Legacy own_headroom contract must remain untouched.
    check(own_headroom(1, 4096, 4096) == 128 * MiB, "own_headroom: single-slot single-chunk stays 128 MiB");
    check(own_headroom(2, 4190, 4352) == 1 * GiB, "own_headroom: multi-slot stays 1 GiB");

    // Preferred ring (48) selected when free VRAM covers driver floor (128+64=192 MiB) + 480 MiB = 672 MiB.
    ZeroLoanWorkspaceInput in{};
    in.keep_loan_flag = false;
    in.beside = false;
    in.single_stage = true;
    in.tokens = 4096;
    in.chunk = 4096;
    in.free_bytes = 700 * MiB;
    in.reserve_bytes = 1024 * MiB;
    in.reserve_given = false;
    in.driver_floor_bytes = 128 * MiB;
    in.need_preferred_bytes = 480 * MiB;
    in.need_tight_bytes = 420 * MiB;

    const ZeroLoanWorkspacePlan p1 = plan_zero_loan_workspace(in);
    check(p1.eligible && p1.fits && p1.ring_depth == kZeroLoanRingPreferred && p1.need_bytes == 480 * MiB &&
              p1.floor_bytes == 192 * MiB && p1.shortfall_bytes == 0,
          "plan_zero_loan_workspace: prefers ring 48 when free VRAM fits driver floor + preferred bytes");

    // Tight ring (36) fallback when 48 does not fit (630 < 672 MiB) but 36 fits (630 >= 612 MiB).
    in.free_bytes = 630 * MiB;
    const ZeroLoanWorkspacePlan p2 = plan_zero_loan_workspace(in);
    check(p2.eligible && p2.fits && p2.ring_depth == kZeroLoanRingTight && p2.need_bytes == 420 * MiB &&
              p2.shortfall_bytes == 0,
          "plan_zero_loan_workspace: falls back to ring 36 when ring 48 exceeds free VRAM");

    // Insufficient VRAM for even ring 36 reports exact shortfall (612 - 500 = 112 MiB).
    in.free_bytes = 500 * MiB;
    const ZeroLoanWorkspacePlan p3 = plan_zero_loan_workspace(in);
    check(p3.eligible && !p3.fits && p3.ring_depth == kZeroLoanRingTight && p3.shortfall_bytes == 112 * MiB,
          "plan_zero_loan_workspace: reports exact shortfall when ring 36 does not fit");

    // Explicit --vram-reserve-mib strictly enforces reserve + 128 MiB floor (1024 + 128 + 420 = 1572 MiB).
    in.free_bytes = 1200 * MiB;
    in.reserve_given = true;
    const ZeroLoanWorkspacePlan p4 = plan_zero_loan_workspace(in);
    check(p4.eligible && !p4.fits && p4.floor_bytes == 1152 * MiB && p4.shortfall_bytes == 372 * MiB,
          "plan_zero_loan_workspace: explicit --vram-reserve-mib honors reserve + 128 MiB floor");

    in.free_bytes = 1700 * MiB;
    const ZeroLoanWorkspacePlan p5 = plan_zero_loan_workspace(in);
    check(p5.eligible && p5.fits && p5.ring_depth == kZeroLoanRingPreferred,
          "plan_zero_loan_workspace: explicit reserve fits preferred ring when headroom suffices");

    // Ineligible cases: >4096 tokens, multi-chunk, beside, multi-stage, keep_loan_flag.
    in.reserve_given = false;
    {
        auto bad = in;
        bad.tokens = 4097;
        bad.chunk = 4352;
        check(!plan_zero_loan_workspace(bad).eligible, "plan_zero_loan_workspace: rejects chunk > 4096");
    }
    {
        auto bad = in;
        bad.tokens = 5000;
        bad.chunk = 4096;
        check(!plan_zero_loan_workspace(bad).eligible, "plan_zero_loan_workspace: rejects multi-chunk (tokens > chunk)");
    }
    {
        auto bad = in;
        bad.beside = true;
        check(!plan_zero_loan_workspace(bad).eligible, "plan_zero_loan_workspace: rejects beside=true");
    }
    {
        auto bad = in;
        bad.single_stage = false;
        check(!plan_zero_loan_workspace(bad).eligible, "plan_zero_loan_workspace: rejects multi-stage");
    }
    {
        auto bad = in;
        bad.keep_loan_flag = true;
        check(!plan_zero_loan_workspace(bad).eligible, "plan_zero_loan_workspace: rejects beside_loan=1");
    }
}

void test_two_layer_lookahead_and_direct_fd_table() {
    using namespace basalt::prefill;
    constexpr uint64_t MiB = 1ull << 20;

    check(stager_ring_depth(true) == 64, "stager_ring_depth: file-backed O_DIRECT ring depth is 64");
    check(stager_ring_depth(false) == 32, "stager_ring_depth: unpinned RAM ring depth is 32");
    check(!skip_willneed_for_ram_reserve(0), "skip_willneed_for_ram_reserve: allows willneed when reserve is 0");
    check(skip_willneed_for_ram_reserve(87040 * MiB),
          "skip_willneed_for_ram_reserve: skips willneed under --ram-reserve-mib 87040");

    // 8 experts across layers L=2 and L+1=3 (layer_end=4):
    // Layer 2: e0 resident (ignore), e1 pinned (rows=40), e2 file-backed (rows=90), e3 file-backed (rows=20 <= cap),
    //          e4 file-backed (rows=55), e5 pinned (rows=55, tie breaks by expert id: e4 < e5).
    // Layer 3: e0 resident (ignore), e1 pinned (ignore in L2), e2 file-backed, e3 file-backed, e4 file-backed, e5 file-backed.
    const std::vector<int32_t> l1_rows = {100, 40, 90, 20, 55, 55, 0, 10};
    auto is_res = [](int64_t, int32_t e) { return e == 0; };
    auto is_pin = [](int64_t, int32_t e) { return e == 1 || e == 5; };
    auto is_file = [](int64_t, int32_t e) { return e >= 2 && e != 5; };

    const TwoLayerLookaheadPlan plan = plan_two_layer_lookahead(
        /*L=*/2, /*layer_end=*/4, /*n_expert=*/8, /*row_cap=*/24, l1_rows.data(), nullptr,
        /*max_l1_slots=*/3, /*max_l2_file_slots=*/2, is_res, is_pin, is_file);

    check(plan.layer1.size() == 3 && plan.layer1[0].expert == 2 && plan.layer1[0].file_backed &&
              plan.layer1[1].expert == 4 && plan.layer1[1].file_backed &&
              plan.layer1[2].expert == 5 && plan.layer1[2].pinned && !plan.layer1[2].file_backed,
          "plan_two_layer_lookahead: L1 mixes pinned + file-backed sorted descending with id tie-break and cap");
    check(plan.layer2.size() == 2 && plan.layer2[0].layer == 3 && plan.layer2[0].expert == 2 &&
              plan.layer2[1].layer == 3 && plan.layer2[1].expert == 3 &&
              plan.layer2[0].file_backed && !plan.layer2[0].pinned,
          "plan_two_layer_lookahead: L2 selects only unresident unpinned file-backed experts for L+1");

    // Final layer (L = layer_end - 1) schedules zero L2 jobs.
    const TwoLayerLookaheadPlan last = plan_two_layer_lookahead(
        /*L=*/3, /*layer_end=*/4, /*n_expert=*/8, /*row_cap=*/24, l1_rows.data(), nullptr,
        /*max_l1_slots=*/4, /*max_l2_file_slots=*/4, is_res, is_pin, is_file);
    check(last.layer2.empty() && last.layer1.size() == 4,
          "plan_two_layer_lookahead: final layer has empty L2 and full L1");

    // NVFP4 full-RAM residency (every non-resident expert pinned, none file-backed) schedules zero L2 jobs.
    const TwoLayerLookaheadPlan nvfp4 = plan_two_layer_lookahead(
        /*L=*/2, /*layer_end=*/4, /*n_expert=*/8, /*row_cap=*/24, l1_rows.data(), nullptr,
        /*max_l1_slots=*/4, /*max_l2_file_slots=*/4,
        [](int64_t, int32_t e) { return e == 0; },
        [](int64_t, int32_t e) { return e > 0; },
        [](int64_t, int32_t) { return false; });
    check(nvfp4.layer2.empty() && nvfp4.layer1.size() == 4 && nvfp4.layer1[0].pinned && !nvfp4.layer1[0].file_backed,
          "plan_two_layer_lookahead: full-RAM NVFP4 produces zero file-backed jobs");

    // DirectFdTable: caches by (backing_fd, file_identity), closes stale fd on OS fd reuse, closes all on destroy.
    std::map<int, std::string> id_map{{10, "dev1:ino100"}, {11, "dev1:ino200"}};
    int next_dfd = 1000;
    int open_calls = 0;
    std::vector<int> closed;
    {
        DirectFdTable tbl(
            [&](int fd, std::string& out) {
                auto it = id_map.find(fd);
                if (it == id_map.end()) return false;
                out = it->second;
                return true;
            },
            [&](int) {
                ++open_calls;
                return next_dfd++;
            },
            [&](int dfd) { closed.push_back(dfd); });

        check(tbl.get_or_open(-1) == -1, "DirectFdTable: rejects negative fd");
        const int d10a = tbl.get_or_open(10);
        const int d10b = tbl.get_or_open(10);
        const int d11 = tbl.get_or_open(11);
        check(d10a == 1000 && d10b == 1000 && d11 == 1001 && open_calls == 2 && tbl.size() == 2,
              "DirectFdTable: caches open direct descriptors across repeated lookups");

        // Simulate OS reusing backing fd 10 for a brand new file inode.
        id_map[10] = "dev1:ino999";
        const int d10c = tbl.get_or_open(10);
        check(d10c == 1002 && open_calls == 3 && closed.size() == 1 && closed[0] == 1000,
              "DirectFdTable: closes stale direct fd and reopens when file_identity changes");
    }
    check(closed.size() == 3 && closed[1] == 1002 && closed[2] == 1001,
          "DirectFdTable: destructor closes all remaining direct descriptors");
}

void test_tier_rank_ssd_weighting() {
    using namespace basalt::models::qwen4exp::serve;
    SwapRanker ranker;

    // 1 layer, 4 experts:
    // e0: VRAM resident victim (usage = 0.5)
    // e1: RAM miss (usage = 3.5, on_ssd = 0) -> eff = 3.5
    // e2: SSD miss (usage = 1.6, on_ssd = 1) -> eff = 1.6 * 2.5 = 4.0 (beats RAM miss!)
    // e3: Peer-held miss (usage = 12.0, peer = 0, on_ssd = 1) -> peer ignores SSD boost -> 12.0 - 10.0 = 2.0
    const std::vector<float> usage = {0.5f, 3.5f, 1.6f, 12.0f};
    const std::vector<int32_t> res = {0, -1, -1, -1};
    const std::vector<int32_t> prof = {0, 1, 2, 3};
    const std::vector<int32_t> peer = {-1, -1, -1, 0};
    const std::vector<uint8_t> prot = {0, 0, 0, 0};
    std::vector<uint8_t> ssd = {0, 0, 1, 1};

    std::vector<Swap> swaps;
    SwapRankInput in{1, 4, usage, res, prof, peer, prot, ssd};
    ranker.across(in, /*base=*/1, /*cap=*/1, /*saturation=*/2, swaps);
    check(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out == 0 && std::fabs(swaps[0].gain - 3.5f) < 1e-4f,
          "tier_rank across: 2.5x SSD miss (1.6 -> 4.0) outranks RAM miss (3.5) and peer expert (12-10=2.0)");

    // Legacy empty on_ssd picks RAM miss e1 (3.5) instead of e2 (1.6).
    SwapRankInput legacy{1, 4, usage, res, prof, peer, prot, {}};
    ranker.across(legacy, /*base=*/1, /*cap=*/1, /*saturation=*/2, swaps);
    check(swaps.size() == 1 && swaps[0].in == 1 && swaps[0].out == 0 && std::fabs(swaps[0].gain - 3.0f) < 1e-4f,
          "tier_rank across: empty on_ssd preserves exact legacy RAM ranking");

    // by_layer also applies 2.5x SSD weighting (e2: 1.2 * 2.5 = 3.0 >= 2.0 beats RAM miss e1: 2.5).
    const std::vector<float> u2 = {0.5f, 2.5f, 1.2f, 11.0f};
    SwapRankInput in_bl{1, 4, u2, res, prof, peer, prot, ssd};
    ranker.by_layer(in_bl, /*promote_load=*/0.0f, /*cap=*/1, /*saturation=*/2, swaps);
    check(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out == 0 && std::fabs(swaps[0].gain - 2.5f) < 1e-4f,
          "tier_rank by_layer: 2.5x SSD miss (1.2 -> 3.0) crosses 2.0 bar and outranks RAM miss (2.5)");

    // SwapRankSnapshot detects 1-bit on_ssd flip.
    SwapRankSnapshot snap;
    snap.take(in);
    check(snap.matches(in), "SwapRankSnapshot: matches identical input with on_ssd");
    ssd[1] = 1;
    check(!snap.matches(in), "SwapRankSnapshot: invalidates when an expert moves to/from SSD");
}

void test_batch_early_df_commit_gate() {
    using namespace basalt::models::qwen4exp::serve;
    const int ok_4x4[4] = {4, 4, 4, 4};
    const int ok_2x7[2] = {7, 7};
    const int over_block[2] = {9, 4};
    const int r17[3] = {6, 6, 5};
    const int bad_zero[2] = {8, 0};

    check(batch_early_df_commit_ok(true, false, false, false, true, 16, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: allows R=16 (4x4) single-card window within block=8");
    check(batch_early_df_commit_ok(true, false, false, false, true, 14, ok_2x7, 2, 8),
          "batch_early_df_commit_ok: allows R=14 (2x7) within block=8");
    check(!batch_early_df_commit_ok(true, false, false, false, true, 17, r17, 3, 8),
          "batch_early_df_commit_ok: rejects R=17 > kBatchEarlyDfMaxRows");
    check(!batch_early_df_commit_ok(true, false, false, false, true, 13, over_block, 2, 8),
          "batch_early_df_commit_ok: rejects segment > block (ring-wrap guard)");
    check(!batch_early_df_commit_ok(true, false, false, false, true, 15, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: rejects R != sum(lens)");
    check(!batch_early_df_commit_ok(true, false, false, false, true, 8, bad_zero, 2, 8),
          "batch_early_df_commit_ok: rejects zero-length segment");
    check(!batch_early_df_commit_ok(false, false, false, false, true, 16, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: rejects df_on=false");
    check(!batch_early_df_commit_ok(true, true, false, false, true, 16, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: rejects df_early_off=true");
    check(!batch_early_df_commit_ok(true, false, true, false, true, 16, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: rejects multi_gpu/tp");
    check(!batch_early_df_commit_ok(true, false, false, true, true, 16, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: rejects pipe_batch_on=true");
    check(!batch_early_df_commit_ok(true, false, false, false, false, 16, ok_4x4, 4, 8),
          "batch_early_df_commit_ok: rejects missing taps event");
}

}  // namespace

int main() {
    test_zero_loan_workspace_policy();
    test_two_layer_lookahead_and_direct_fd_table();
    test_tier_rank_ssd_weighting();
    test_batch_early_df_commit_gate();
    if (g_fail != 0) {
        std::printf("FAILED: %d check(s)\n", g_fail);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}

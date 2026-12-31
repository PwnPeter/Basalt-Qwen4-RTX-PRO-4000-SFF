// tests/models/qwen4exp/serve/tier_rank_ssd_test.cpp - 3-tier SSD-miss weighted adaptive ranking tests (CPU only).
#include "models/qwen4exp/serve/tier_rank.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    using basalt::models::qwen4exp::serve::kFileMissWeight;
    using basalt::models::qwen4exp::serve::Swap;
    using basalt::models::qwen4exp::serve::SwapRankInput;
    using basalt::models::qwen4exp::serve::SwapRankSnapshot;
    using basalt::models::qwen4exp::serve::SwapRanker;

    SwapRanker ranker;
    std::vector<Swap> swaps;

    // 1. Across-layer ranking: SSD miss (u=1.0 -> eff=2.5) outranks RAM miss (u=2.0 -> eff=2.0).
    {
        const std::vector<float> usage = {0.0f, 0.0f, 2.0f, 1.0f};
        const std::vector<int32_t> res = {0, 1, -1, -1};
        const std::vector<int32_t> profile = {0, 1, 2, 3};
        const std::vector<uint8_t> on_file = {0, 0, 0, 1};
        const SwapRankInput in{1, 4, usage, res, profile, {}, {}, on_file};
        const bool sat = ranker.across(in, 2, 2, 4, swaps);
        check(!sat && swaps.size() == 2 && swaps[0].in == 3 && swaps[1].in == 2 &&
                  std::fabs(swaps[0].gain - 1.0f * kFileMissWeight) < 1e-5f,
              "across: SSD miss (u=1.0 * 2.5 = 2.5) outranks RAM miss (u=2.0)");
    }

    // 2. Main-pass admission threshold: SSD miss with u=0.6 (eff=1.5) qualifies; RAM miss with u=0.6 does not.
    {
        const std::vector<float> usage = {0.0f, 0.0f, 0.6f, 0.6f};
        const std::vector<int32_t> res = {0, 1, -1, -1};
        const std::vector<int32_t> profile = {0, 1, 2, 3};
        const std::vector<uint8_t> on_file = {0, 0, 0, 1};
        const SwapRankInput in{1, 4, usage, res, profile, {}, {}, on_file};
        (void) ranker.across(in, 2, 2, 4, swaps);
        check(swaps.size() == 1 && swaps[0].in == 3,
              "across: SSD miss at u=0.6 enters main pass while RAM miss at u=0.6 does not");
    }

    // 3. Per-layer ranking: SSD miss (u=1.2 -> eff=3.0) outranks RAM miss (u=2.5 -> eff=2.5).
    {
        const std::vector<float> usage = {0.0f, 0.0f, 2.5f, 1.2f};
        const std::vector<int32_t> res = {0, 1, -1, -1};
        const std::vector<int32_t> profile = {0, 1, 2, 3};
        const std::vector<uint8_t> on_file = {0, 0, 0, 1};
        const SwapRankInput in{1, 4, usage, res, profile, {}, {}, on_file};
        (void) ranker.by_layer(in, 0.0f, 2, 4, swaps);
        check(swaps.size() == 2 && swaps[0].in == 3 && swaps[1].in == 2,
              "by_layer: SSD miss (u=1.2 * 2.5 = 3.0) outranks RAM miss (u=2.5)");
    }

    // 4. Peer-held experts never receive SSD-miss weighting even if on_file bit were set.
    {
        const std::vector<float> usage = {0.0f, 2.0f};
        const std::vector<int32_t> res = {0, -1};
        const std::vector<int32_t> profile = {0, 1};
        const std::vector<int32_t> peer = {-1, 0};
        const std::vector<uint8_t> on_file = {0, 1};
        const SwapRankInput in{1, 2, usage, res, profile, peer, {}, on_file};
        (void) ranker.across(in, 1, 1, 2, swaps);
        check(swaps.empty(), "peer-held expert keeps peer promotion margin and ignores on_file weight");
    }

    // 5. Empty on_file preserves exact 2-tier ranking (zero change on 100%-RAM NVFP4).
    {
        const std::vector<float> usage = {0.0f, 0.0f, 2.0f, 1.0f};
        const std::vector<int32_t> res = {0, 1, -1, -1};
        const std::vector<int32_t> profile = {0, 1, 2, 3};
        const SwapRankInput in{1, 4, usage, res, profile, {}, {}};
        (void) ranker.across(in, 1, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].in == 2 && std::fabs(swaps[0].gain - 2.0f) < 1e-6f,
              "empty on_file keeps exact 2-tier ranking");
    }

    // 6. SwapRankSnapshot invalidates when on_file changes (prevents stale rank_ahead after tier swap).
    {
        const std::vector<float> usage = {0.0f, 2.0f};
        const std::vector<int32_t> res = {0, -1};
        const std::vector<int32_t> profile = {0, 1};
        std::vector<uint8_t> on_file = {0, 1};
        SwapRankSnapshot snap;
        snap.take({1, 2, usage, res, profile, {}, {}, on_file});
        check(snap.matches({1, 2, usage, res, profile, {}, {}, on_file}),
              "SwapRankSnapshot matches identical on_file flags");
        on_file[1] = 0;
        check(!snap.matches({1, 2, usage, res, profile, {}, {}, on_file}),
              "SwapRankSnapshot invalidates when an expert moves from file tier to RAM tier");
        check(!snap.matches({1, 2, usage, res, profile, {}, {}}),
              "SwapRankSnapshot invalidates when on_file span size changes");
    }

    // A promoted expert without a RAM copy returns to disk on eviction.
    {
        const std::vector<float> usage = {2.0f, 3.0f, 2.0f};
        const std::vector<int32_t> res = {0, 1, -1}, profile = {0, 1, 2};
        const std::vector<uint8_t> disk = {1, 0, 1};
        const SwapRankInput in{1, 3, usage, res, profile, {}, {}, disk};
        (void) ranker.across(in, 1, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out == 1 && swaps[0].gain == 2.0f,
              "an equally hot disk-backed resident survives an SSD promotion across layers");
        (void) ranker.by_layer(in, 0.0f, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].out == 1 && swaps[0].gain == 2.0f,
              "per-layer ranking also prices the cost of the next miss after eviction");
        const std::vector<int32_t> peer = {0, -1, -1};
        const SwapRankInput mirrored{1, 3, usage, res, profile, peer, {}, disk};
        (void) ranker.across(mirrored, 1, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].out == 0, "peer copies remove the SSD eviction penalty");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}

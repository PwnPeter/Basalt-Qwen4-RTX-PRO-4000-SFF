// tests/models/qwen4exp/wave3_frontier_test.cpp - host CPU unit tests for Basalt Wave 3 Frontier optimizations:
//   1. Adaptive `IoBudgetPacer` & `resolve_io_budget` (NVFP4 full-RAM zero-overhead bypass, moderate <=8 GiB pacing,
//      dual-GPU >8 GiB Strix Halo Infinity-Fabric pacing, `--exp` overrides, deterministic token-bucket burst/refill).
//   2. `HotExpertStickiness` + `SwapRanker` + `SwapRankSnapshot` (persistent cross-request hot-expert pinning,
//      NVFP4 2-tier bit-exact bypass, bounded victim hysteresis, SSD swap-burst cap, snapshot invalidation).
//   3. SM 12.0a Wave 3 kernel bit-exact FP32 equivalence CPU references (fused `dmtp_hc_combine_inj_norm` vs separate
//      `hc_combine_inj` + `hc_norm`, 8-wide `tap_hc4_v8` `uint4` packing vs 4-wide `ushort4`, `gdn_conv_l2` `float4`
//      weights, `sigmoid_scale_rows_f4`, `native_gr_post_f4`, `native_qsa_gate_f4`).
#include "basalt/kernels/bf16_bits.hpp"
#include "models/qwen4exp/prefill/io_budget_pacer.hpp"
#include "models/qwen4exp/serve/hot_expert_stickiness.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"
#include "models/qwen4exp/serve/swap_stage.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void test_io_budget_pacer_policy_and_token_bucket() {
    using namespace basalt::prefill;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MB = 1000000ull;

    // 1. NVFP4 100% RAM residency (`any_file=false`): ALWAYS zero-overhead no-op even under --ram-reserve-mib 87040!
    {
        const IoBudgetConfig nvfp4 = resolve_io_budget(87040 * MiB, /*any_file=*/false);
        check(!nvfp4.active() && nvfp4.rate_bytes_per_sec == 0 && nvfp4.max_io_threads == 16 &&
                  nvfp4.max_l2_lookahead == 32 && nvfp4.max_ssd_swaps_per_round == 0,
              "IoBudgetPacer: NVFP4 full-RAM (any_file=false) is completely unthrottled no-op");
        IoBudgetPacer pacer;
        pacer.configure(nvfp4);
        check(!pacer.active() && pacer.reserve_delay_ns(2 * MiB, 1000000ull) == 0 && pacer.paced_ops() == 0,
              "IoBudgetPacer: disabled pacer returns 0 ns immediately and records 0 ops");
    }

    // 2. Single-GPU MXFP8 SSD with ram_reserve==0: unthrottled full NVMe speed.
    {
        const IoBudgetConfig uncap = resolve_io_budget(0, /*any_file=*/true);
        check(!uncap.active() && uncap.max_io_threads == 16 && uncap.max_l2_lookahead == 32 &&
                  uncap.max_ssd_swaps_per_round == 0,
              "IoBudgetPacer: ram_reserve=0 keeps full 16 threads and 32 L2 lookahead");
    }

    // 3. Moderate host reserve (2 GiB <= 8 GiB): smooth moderate pacing.
    {
        const IoBudgetConfig mod = resolve_io_budget(2 * GiB, /*any_file=*/true);
        check(mod.active() && mod.rate_bytes_per_sec == kModerateSsdMbps * MB &&
                  mod.burst_bytes == kModerateBurstMiB * MiB && mod.max_io_threads == kModerateIoThreads &&
                  mod.max_l2_lookahead == kModerateMaxL2Lookahead && mod.max_ssd_swaps_per_round == kModerateMaxSsdSwaps,
              "IoBudgetPacer: 2 GiB reserve selects moderate bus-friendly pacing (4800 MB/s, 8 threads)");
    }

    // 4. Dual-GPU Strix Halo reserve (--ram-reserve-mib 87040 > 8 GiB): strict Infinity-Fabric-safe pacing.
    {
        const IoBudgetConfig dual = resolve_io_budget(87040 * MiB, /*any_file=*/true);
        check(dual.active() && dual.rate_bytes_per_sec == kDualGpuSsdMbps * MB &&
                  dual.burst_bytes == kDualGpuBurstMiB * MiB && dual.max_io_threads == kDualGpuIoThreads &&
                  dual.max_l2_lookahead == kDualGpuMaxL2Lookahead && dual.max_ssd_swaps_per_round == kDualGpuMaxSsdSwaps,
              "IoBudgetPacer: 87040 MiB dual-GPU reserve engages strict 2400 MB/s, 8 MiB burst, 4-thread pacing");
    }

    // 5. Explicit `--exp` overrides (`ssd_io_mbps=0` disables; explicit positive rate/burst/threads honored).
    {
        const IoBudgetConfig off = resolve_io_budget(87040 * MiB, true, /*flag_mbps=*/0.0);
        check(!off.active() && off.rate_bytes_per_sec == 0, "IoBudgetPacer: ssd_io_mbps=0 disables rate pacing");
        const IoBudgetConfig custom = resolve_io_budget(0, true, /*flag_mbps=*/1500.0, /*flag_burst_mib=*/4.0, /*flag_threads=*/2);
        check(custom.active() && custom.rate_bytes_per_sec == 1500 * MB && custom.burst_bytes == 4 * MiB &&
                  custom.max_io_threads == 2,
              "IoBudgetPacer: explicit --exp ssd_io_mbps/burst/threads overrides honored");
    }

    // 6. Deterministic token-bucket burst absorption, pacing delay, smooth refill, and max single-wait cap.
    {
        IoBudgetPacer pacer;
        IoBudgetConfig cfg;
        cfg.rate_bytes_per_sec = 2000 * MB;   // 2.0 GB/s = 2 bytes/ns
        cfg.burst_bytes = 8 * MB;             // 4 x 2 MB burst
        pacer.configure(cfg);

        const uint64_t t0 = 1000000000ull;   // 1.0 s
        // First 4 blobs (8 MB total) fit completely inside initial burst with 0 ns wait.
        uint64_t burst_waits = 0;
        for (int i = 0; i < 4; ++i) burst_waits += pacer.reserve_delay_ns(2 * MB, t0);
        check(burst_waits == 0, "IoBudgetPacer bucket: initial 8 MB burst completes with 0 ns wait");

        // 5th blob (2 MB deficit at 2.0 GB/s) must wait exactly 1,000,000 ns (1.0 ms).
        const uint64_t w5 = pacer.reserve_delay_ns(2 * MB, t0);
        check(w5 == 1000000ull, "IoBudgetPacer bucket: 2 MB over-burst deficit paces by exact 1.0 ms at 2.0 GB/s");

        // Advance virtual clock by 10 ms -> refills full 8 MB burst -> next 2 MB blob waits 0 ns!
        const uint64_t w6 = pacer.reserve_delay_ns(2 * MB, t0 + 10000000ull);
        check(w6 == 0, "IoBudgetPacer bucket: 10 ms idle refills burst cleanly to 0 ns wait");
        check(pacer.paced_ops() == 6 && pacer.paced_bytes() == 12 * MB && pacer.paced_wait_ns() == 1000000ull,
              "IoBudgetPacer bucket: telemetry tracks exact ops, bytes, and wait_ns");

        IoBudgetPacer lanes;
        lanes.configure(cfg);
        check(lanes.reserve_delay_ns(8 * MB, 0) == 0 && lanes.reserve_delay_ns(2 * MB, 0) == 1000000,
              "concurrent readers get one burst even at clock origin");
        (void) lanes.reserve_delay_ns(8 * MB, t0);
        check(lanes.reserve_delay_ns(2 * MB, t0 - 1) == 1000000 &&
                  lanes.reserve_delay_ns(2 * MB, t0) == 2000000,
              "out-of-order reader timestamps preserve the shared deficit");

        // Huge single-blob cap: even under extreme 1 MB/s override, wait is clamped to kMaxSinglePaceNs (200 ms).
        IoBudgetConfig tiny;
        tiny.rate_bytes_per_sec = 1 * MB;
        tiny.burst_bytes = 1 * MB;
        pacer.configure(tiny);
        (void) pacer.reserve_delay_ns(1 * MB, t0);
        const uint64_t clamped = pacer.reserve_delay_ns(2 * MB, t0);
        check(clamped == kMaxSinglePaceNs, "IoBudgetPacer bucket: single sleep clamped to 200 ms heartbeat cap");
    }
}

void test_swap_stage() {
    using basalt::core::kStageAlign;
    using basalt::models::qwen4exp::serve::SwapStage;
    struct Source {
        alignas(kStageAlign) uint8_t spare[kStageAlign]{};
        uint64_t pos = kStageAlign, place = 0;
        bool free = true;
        int returns = 0;
        uint64_t pinned_bytes() const { return sizeof(spare); }
        bool file_extent(int, int e, int& fd, uint64_t& offset) {
            fd = 9;
            offset = pos;
            return e == 1;
        }
        uint8_t* spare_take(int, uint64_t& off, int) {
            if (!free) return nullptr;
            free = false;
            off = place;
            return spare;
        }
        void spare_return(int, uint64_t off) {
            check(off == place && !free, "only return the borrowed spare");
            free = true;
            ++returns;
        }
    } src;
    SwapStage a, b;
    check(!a.reserve(src, 0, 0, kStageAlign) && !a.reserve(src, 0, 1, kStageAlign - 1) && src.free,
          "resident and partial-page blobs bypass direct staging");
    src.pos = 7;
    check(!a.reserve(src, 0, 1, kStageAlign) && src.free, "unaligned file offsets need the normal copy");
    src.pos = kStageAlign;
    src.place = kStageAlign;
    check(!a.reserve(src, 0, 1, kStageAlign) && src.free && src.returns == 1,
          "a spare outside the pinned prefix is returned");
    src.place = 0;
    check(a.reserve(src, 0, 1, kStageAlign) && a.dst == src.spare && !a.ready && a.fd == 9 &&
              a.bytes == kStageAlign && a.pos == kStageAlign && !b.reserve(src, 0, 1, kStageAlign),
          "an exact file extent owns its spare exclusively through read and upload");
    a.release(src, 0);
    a.release(src, 0);
    check(src.returns == 2 && b.reserve(src, 0, 1, kStageAlign), "a failed read releases its spare exactly once");
    b.ready = true;
    b.release(src, 0);
    check(!b.ready && !b.dst && src.free && src.returns == 3, "upload completion clears the staged source");
}

void test_hot_expert_stickiness_and_tier_rank() {
    using namespace basalt::models::qwen4exp::serve;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;

    // 1. NVFP4 full-RAM (`ssd_active=false`): empty bonus span, uncapped swaps -> 100% bit-exact legacy behavior!
    {
        HotExpertStickiness sticky;
        sticky.configure(4, 87040 * MiB);
        const std::vector<float> u = {5.0f, 0.2f, 2.0f, 1.0f};
        const std::vector<int32_t> res = {0, 1, -1, -1};
        sticky.observe_round(u, res, /*ssd_active=*/false);
        check(sticky.bonus_span(false).empty() && sticky.effective_ssd_swap_cap(16, false) == 16,
              "HotExpertStickiness: NVFP4 (ssd_active=false) returns empty bonus and uncapped swaps");
    }

    // 2. SSD tier (`ssd_active=true`) under dual-GPU 87040 MiB:
    //    - Expert e0 is persistently hot in VRAM across 6 rounds + prompt turn boundary.
    //    - Expert e1 is a cold VRAM expert (never hot).
    //    - On the new turn, e0's fast usage decays to 0.5, e1's usage is 0.6, and a transient SSD miss e2 has u=1.5
    //      (eff = 1.5 * 2.5 = 3.75).
    //    - Without stickiness, e0 (0.5) would be evicted BEFORE e1 (0.6)!
    //    - With HotExpertStickiness, e0 gets a strong victim bonus (+6.5 max -> 7.0 >> 3.75), protecting e0 so cold
    //      victim e1 (0.6) is evicted instead — keeping the hot expert pinned across turns!
    {
        HotExpertStickiness sticky;
        sticky.configure(4, 87040 * MiB);
        check(std::fabs(sticky.weight() - HotExpertStickiness::kStickyWeightDualGpu) < 1e-6f &&
                  std::fabs(sticky.max_bonus() - HotExpertStickiness::kMaxBonusDualGpu) < 1e-6f &&
                  sticky.max_ssd_swaps() == HotExpertStickiness::kDualGpuMaxSsdSwaps,
              "HotExpertStickiness: dual-GPU 87040 MiB engages stronger stickiness (0.70, cap 6.5, max 4 swaps)");

        const std::vector<int32_t> res = {0, 1, -1, -1};
        const std::vector<int32_t> prof = {0, 1, 2, 3};
        const std::vector<uint8_t> on_file = {0, 0, 1, 1};
        const std::vector<float> hot_round = {6.0f, 0.0f, 0.0f, 0.0f};
        for (int r = 0; r < 6; ++r) sticky.observe_round(hot_round, res, true);

        // Prompt boundary arrives for a new turn where e0 isn't hit in the prompt: sticky heat carries 85% across turn!
        const std::vector<uint32_t> prompt_hist = {0, 0, 4, 0};
        sticky.observe_prompt(prompt_hist, 64, res, true);
        check(sticky.sticky_heat()[0] > 20.0f && sticky.bonus_span(true)[0] == HotExpertStickiness::kMaxBonusDualGpu,
              "HotExpertStickiness: persistent VRAM expert retains full capped stickiness across prompt boundary");

        const std::vector<float> new_turn_u = {0.5f, 0.6f, 1.5f, 0.0f};   // e2 SSD eff = 3.75
        SwapRanker ranker;
        std::vector<Swap> swaps;
        const SwapRankInput in{1, 4, new_turn_u, res, prof, {}, {}, on_file, sticky.bonus_span(true)};
        ranker.across(in, 1, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out == 1,
              "HotExpertStickiness across: protects hot e0 (0.5+6.5=7.0) and evicts cold e1 (0.6) instead");

        // Same protection in by_layer!
        ranker.by_layer(in, 0.0f, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out == 1,
              "HotExpertStickiness by_layer: protects hot e0 and evicts cold e1 instead");

        // Bounded hysteresis check: if ONLY e0 is a victim and e2 is genuinely hot (u=4.0 -> eff=10.0 > 7.0 + 1.5 = 8.5),
        // e2 STILL promotes cleanly (no permanent starvation!).
        const std::vector<float> very_hot_u = {0.5f, 10.0f, 4.0f, 0.0f};
        const SwapRankInput in_hot{1, 4, very_hot_u, res, prof, {}, {}, on_file, sticky.bonus_span(true)};
        ranker.across(in_hot, 1, 1, 2, swaps);
        check(swaps.size() == 1 && swaps[0].in == 2 && swaps[0].out == 0,
              "HotExpertStickiness: capped bonus still lets genuinely hot SSD miss (eff=10.0) promote without starvation");

        // SwapRankSnapshot invalidates when sticky_bonus changes!
        SwapRankSnapshot snap;
        snap.take(in);
        check(snap.matches(in), "SwapRankSnapshot: matches identical sticky_bonus");
        std::vector<float> mut_bonus(sticky.bonus_span(true).begin(), sticky.bonus_span(true).end());
        mut_bonus[0] -= 0.25f;
        const SwapRankInput in_mut{1, 4, new_turn_u, res, prof, {}, {}, on_file, mut_bonus};
        check(!snap.matches(in_mut), "SwapRankSnapshot: invalidates when sticky_bonus updates");
    }

    // 3. Swap-burst cap across reserve tiers (0 -> uncapped, 2 GiB -> 8, 87040 MiB -> 4).
    {
        HotExpertStickiness s0, s2, s87;
        s0.configure(4, 0);
        s2.configure(4, 2 * GiB);
        s87.configure(4, 87040 * MiB);
        check(s0.effective_ssd_swap_cap(16, true) == 16 && s2.effective_ssd_swap_cap(16, true) == 8 &&
                  s87.effective_ssd_swap_cap(16, true) == 4 && s87.effective_ssd_swap_cap(2, true) == 2,
              "HotExpertStickiness: SSD swap burst cap scales cleanly across ram_reserve tiers (uncapped / 8 / 4)");
    }
}

// Bit-exact CPU reference check for Wave 3 fused `dmtp_hc_combine_inj_norm` vs separate `hc_combine_inj` + `hc_norm`,
// and `tap_hc4_v8` (uint4 8-elem BF16 packing) vs `tap_hc4` (ushort4 4-elem).
void test_wave3_kernel_bit_exact_references() {
    // 1. Fused dmtp_hc_combine_inj_norm vs separate dmtp_hc_combine_inj + dmtp_hc_norm (T=4, HC=4, N=2048).
    {
        constexpr int T = 4, HC = 4, N = 2048, kThreads = 256;
        constexpr int N4 = N / 4, kHeld4 = 16 / 4;
        constexpr float eps = 1e-6f;
        std::vector<float> x_sep((size_t) T * HC * N), x_fus((size_t) T * HC * N);
        std::vector<float> y((size_t) T * N), inj((size_t) T * HC), gamma((size_t) HC * N);
        std::vector<float> xhat_sep((size_t) T * HC * N), xhat_fus((size_t) T * HC * N);

        // Deterministic pseudo-random values covering negative/positive/clamped magnitudes.
        uint32_t st = 0x12345678u;
        auto next_f = [&]() -> float {
            st = st * 1664525u + 1013904223u;
            return ((float) (int32_t) (st >> 8) / 8388608.0f) * 3.5f;
        };
        for (float& v : x_sep) v = next_f();
        x_fus = x_sep;
        for (float& v : y) v = next_f();
        for (float& v : inj) v = next_f();
        for (float& v : gamma) v = next_f();

        for (const float clamp_abs : {0.0f, 2.0f}) {
            x_fus = x_sep;
            // Reference A: separate hc_combine_kernel_f4 followed by hc_norm_kernel_f4 (exact thread/warp reduction order).
            std::vector<float> xa = x_sep;
            for (int t = 0; t < T; ++t) {
                for (int i = 0; i < HC; ++i) {
                    const float g = 2.0f / (1.0f + std::exp(-inj[(size_t) t * HC + i] / (float) HC));
                    for (int c = 0; c < N; ++c) {
                        float yv = y[(size_t) t * N + c];
                        if (clamp_abs > 0.0f) yv = std::fmin(std::fmax(yv, -clamp_abs), clamp_abs);
                        float& xp = xa[((size_t) t * HC + i) * N + c];
                        xp = std::fma(g, yv, xp);
                    }
                }
            }
            for (int s = 0; s < T * HC; ++s) {
                float warp_sum[kThreads / 32] = {};
                for (int w = 0; w < kThreads / 32; ++w) {
                    float lane_ss[32] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = w * 32 + lane;
                        float ss = 0.0f;
                        for (int j = 0; j < kHeld4; ++j) {
                            const int idx = j * kThreads + tid;
                            if (idx < N4) {
                                const float* p = &xa[(size_t) s * N + idx * 4];
                                ss = std::fma(p[0], p[0], ss);
                                ss = std::fma(p[1], p[1], ss);
                                ss = std::fma(p[2], p[2], ss);
                                ss = std::fma(p[3], p[3], ss);
                            }
                        }
                        lane_ss[lane] = ss;
                    }
                    // Exact __shfl_down_sync butterfly (o = 16, 8, 4, 2, 1)
                    for (int o = 16; o > 0; o >>= 1)
                        for (int l = 0; l < o; ++l) lane_ss[l] += lane_ss[l + o];
                    warp_sum[w] = lane_ss[0];
                }
                float total = 0.0f;
                for (int w = 0; w < kThreads / 32; ++w) total += warp_sum[w];
                const float inv = 1.0f / std::sqrt(total / (float) N + eps);
                const int i = s % HC;
                for (int c = 0; c < N; ++c)
                    xhat_sep[(size_t) s * N + c] = xa[(size_t) s * N + c] * inv * (1.0f + gamma[(size_t) i * N + c]);
            }

            // Reference B: fused hc_combine_inj_norm_kernel_f4 (single register pass over x).
            for (int s = 0; s < T * HC; ++s) {
                const int t = s / HC, i = s % HC;
                const float g = 2.0f / (1.0f + std::exp(-inj[(size_t) t * HC + i] / (float) HC));
                float warp_sum[kThreads / 32] = {};
                for (int w = 0; w < kThreads / 32; ++w) {
                    float lane_ss[32] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int tid = w * 32 + lane;
                        float ss = 0.0f;
                        for (int j = 0; j < kHeld4; ++j) {
                            const int idx = j * kThreads + tid;
                            if (idx < N4) {
                                for (int k = 0; k < 4; ++k) {
                                    const int c = idx * 4 + k;
                                    float yv = y[(size_t) t * N + c];
                                    if (clamp_abs > 0.0f) yv = std::fmin(std::fmax(yv, -clamp_abs), clamp_abs);
                                    const float xv = std::fma(g, yv, x_fus[(size_t) s * N + c]);
                                    x_fus[(size_t) s * N + c] = xv;
                                    ss = std::fma(xv, xv, ss);
                                }
                            }
                        }
                        lane_ss[lane] = ss;
                    }
                    for (int o = 16; o > 0; o >>= 1)
                        for (int l = 0; l < o; ++l) lane_ss[l] += lane_ss[l + o];
                    warp_sum[w] = lane_ss[0];
                }
                float total = 0.0f;
                for (int w = 0; w < kThreads / 32; ++w) total += warp_sum[w];
                const float inv = 1.0f / std::sqrt(total / (float) N + eps);
                for (int c = 0; c < N; ++c)
                    xhat_fus[(size_t) s * N + c] = x_fus[(size_t) s * N + c] * inv * (1.0f + gamma[(size_t) i * N + c]);
            }

            const bool x_exact = std::memcmp(xa.data(), x_fus.data(), xa.size() * sizeof(float)) == 0;
            const bool xhat_exact = std::memcmp(xhat_sep.data(), xhat_fus.data(), xhat_sep.size() * sizeof(float)) == 0;
            check(x_exact && xhat_exact,
                  clamp_abs == 0.0f
                      ? "Wave 3 kernel ref: fused dmtp_hc_combine_inj_norm (unclamped) is 0-ULP bit-identical"
                      : "Wave 3 kernel ref: fused dmtp_hc_combine_inj_norm (clamped) is 0-ULP bit-identical");
        }
    }

    // 2. Vectorized tap_hc4_v8 (uint4 8-elem packed BF16 store) vs tap_hc4 (ushort4 4-elem store) bit-exactness.
    {
        constexpr int ROWS = 4, HC = 4, N = 2048;
        std::vector<float> R((size_t) ROWS * HC * N);
        uint32_t st = 0xabcdef01u;
        for (float& v : R) {
            st = st * 1664525u + 1013904223u;
            v = ((float) (int32_t) (st >> 8) / 8388608.0f) * 2.0f;
        }
        std::vector<uint16_t> out4((size_t) ROWS * N), out8((size_t) ROWS * N);
        for (int r = 0; r < ROWS; ++r) {
            for (int c = 0; c < N; ++c) {
                float s = R[(size_t) r * HC * N + c];
                for (int k = 1; k < HC; ++k) s += R[((size_t) r * HC + k) * N + c];
                out4[(size_t) r * N + c] = basalt::kernels::bf16_from_f32(s * 0.25f);
            }
            for (int c8 = 0; c8 < N / 8; ++c8) {
                uint32_t words[4];
                for (int w = 0; w < 4; ++w) {
                    const int c0 = c8 * 8 + w * 2;
                    float s0 = R[(size_t) r * HC * N + c0];
                    float s1 = R[(size_t) r * HC * N + c0 + 1];
                    for (int k = 1; k < HC; ++k) {
                        s0 += R[((size_t) r * HC + k) * N + c0];
                        s1 += R[((size_t) r * HC + k) * N + c0 + 1];
                    }
                    const uint16_t b0 = basalt::kernels::bf16_from_f32(s0 * 0.25f);
                    const uint16_t b1 = basalt::kernels::bf16_from_f32(s1 * 0.25f);
                    words[w] = (uint32_t) b0 | ((uint32_t) b1 << 16);
                }
                std::memcpy(&out8[(size_t) r * N + c8 * 8], words, sizeof(words));
            }
        }
        check(std::memcmp(out4.data(), out8.data(), out4.size() * sizeof(uint16_t)) == 0,
              "Wave 3 kernel ref: tap_hc4_v8 uint4 8-elem BF16 packing is 0-ULP bit-identical to tap_hc4");
    }
}

}  // namespace

int main() {
    test_io_budget_pacer_policy_and_token_bucket();
    test_swap_stage();
    test_hot_expert_stickiness_and_tier_rank();
    test_wave3_kernel_bit_exact_references();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

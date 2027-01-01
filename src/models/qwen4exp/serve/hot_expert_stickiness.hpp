// src/models/qwen4exp/serve/hot_expert_stickiness.hpp - persistent cross-request hot-expert pinning and adaptive
// SSD swap-burst limiting so file-backed (MXFP8 SSD) experts stay hotter in the VRAM pool across consecutive requests
// with fewer redundant NVMe re-reads, while leaving 100% RAM-resident NVFP4 ranking bit-for-bit untouched.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// Retention factor for VRAM-resident experts across prompt boundaries when SSD/file-backed tiering is active
/// (vs 0.30f for fast RAM-resident swap tiers), preventing turn-boundary thrashing of persistently hot experts.
inline constexpr float kSsdResidentSeedKeep = 0.65f;

/// Persistent cross-request heat tracker that adds a bounded eviction stickiness bonus to VRAM-resident experts when
/// the engine is serving from an SSD/file-backed tier (`ssd_active == true`).
/// - Active by default whenever file-backed experts exist (zero `default=false` traps).
/// - Strengthens stickiness and caps adaptive burst swaps when `ram_reserve_bytes > 0` (and more strongly above 8 GiB
///   dual-GPU reservation) to protect shared LPDDR5X / Infinity Fabric bandwidth.
/// - Returns an empty `sticky_bonus` span when `ssd_active == false`, preserving 100% exact NVFP4 RAM behavior.
class HotExpertStickiness {
public:
    static constexpr uint64_t kDualGpuRamReserveThreshold = 8ull << 30;
    static constexpr float kRoundDecay = 0.96f;
    static constexpr float kPromptDecay = 0.85f;
    static constexpr float kResidentReinforce = 1.15f;
    static constexpr float kHeatCap = 32.0f;
    static constexpr float kStickyWeightBase = 0.58f;
    static constexpr float kStickyWeightDualGpu = 0.70f;
    static constexpr float kMaxBonusBase = 5.5f;
    static constexpr float kMaxBonusDualGpu = 6.5f;
    static constexpr size_t kModerateMaxSsdSwaps = 8;
    static constexpr size_t kDualGpuMaxSsdSwaps = 4;
    static constexpr size_t kMaxDirectSwaps = 32;   ///< cold-start experts an SSD reads well within one window
    static constexpr size_t kWarmMaxDirectSwaps = 16;
    static constexpr double kHitRateWarmThreshold = 0.75;
    static constexpr double kHitRateHotThreshold = 0.86;
    static constexpr double kHitRateSaturatedThreshold = 0.94;
    static constexpr double kTopicShiftSampleCutoff = 0.55;
    static constexpr double kTopicShiftDropMargin = 0.15;
    static constexpr double kPromptHitRateDecay = 0.80;

    void configure(size_t total_experts, uint64_t ram_reserve_bytes) {
        sticky_heat_.assign(total_experts, 0.0f);
        victim_bonus_.assign(total_experts, 0.0f);
        ram_reserve_bytes_ = ram_reserve_bytes;
        if (ram_reserve_bytes > kDualGpuRamReserveThreshold) {
            weight_ = kStickyWeightDualGpu;
            max_bonus_ = kMaxBonusDualGpu;
            max_ssd_swaps_ = kDualGpuMaxSsdSwaps;
        } else if (ram_reserve_bytes > 0) {
            weight_ = kStickyWeightBase;
            max_bonus_ = kMaxBonusBase;
            max_ssd_swaps_ = kModerateMaxSsdSwaps;
        } else {
            weight_ = kStickyWeightBase;
            max_bonus_ = kMaxBonusBase;
            max_ssd_swaps_ = 0;   // uncapped when ram_reserve == 0
        }
        hit_ewma_ = 0.0;
        hit_samples_ = 0;
    }

    void reset() {
        std::fill(sticky_heat_.begin(), sticky_heat_.end(), 0.0f);
        std::fill(victim_bonus_.begin(), victim_bonus_.end(), 0.0f);
        hit_ewma_ = 0.0;
        hit_samples_ = 0;
    }

    /// Updates asymmetric EWMA resident hit rate (`hits / (hits + misses)`) so warm SSD steady-state smoothly throttles
    /// redundant NVMe swap churn (preventing >90 C controller throttling) while dropping rapidly on topic shifts.
    void observe_hit_rate(uint64_t hits_delta, uint64_t misses_delta, bool ssd_active) {
        if (!ssd_active) return;
        const uint64_t total = hits_delta + misses_delta;
        if (total == 0) return;
        const double sample = (double) hits_delta / (double) total;
        if (hit_samples_ == 0) {
            hit_ewma_ = sample;
        } else if (sample < kTopicShiftSampleCutoff && sample + kTopicShiftDropMargin < hit_ewma_) {
            hit_ewma_ = 0.50 * sample + 0.50 * hit_ewma_;
        } else {
            hit_ewma_ = 0.25 * sample + 0.75 * hit_ewma_;
        }
        ++hit_samples_;
    }

    /// Updates slow-decaying persistent heat from one adaptive round's routing counts before fast decay.
    void observe_round(std::span<const float> usage, std::span<const int32_t> host_res, bool ssd_active) {
        if (!ssd_active || usage.empty()) return;
        if (sticky_heat_.size() != usage.size()) configure(usage.size(), ram_reserve_bytes_);
        const size_t n = usage.size();
        const bool have_res = host_res.size() == n;
        for (size_t i = 0; i < n; ++i) {
            const bool res = have_res && host_res[i] >= 0;
            const float add = usage[i] * (res ? kResidentReinforce : 1.0f);
            const float h = std::min(kHeatCap, sticky_heat_[i] * kRoundDecay + add);
            sticky_heat_[i] = h;
            victim_bonus_[i] = res ? std::min(max_bonus_, h * weight_) : 0.0f;
        }
    }

    /// Carries persistent heat across a new request's prompt boundary (slow 0.85x decay instead of 0.30x wipe)
    /// and folds in the prompt's routing histogram scaled to 64 tokens.
    void observe_prompt(std::span<const uint32_t> hist, int64_t tokens, std::span<const int32_t> host_res,
                        bool ssd_active) {
        if (!ssd_active || tokens <= 0 || hist.empty()) return;
        if (sticky_heat_.size() != hist.size()) configure(hist.size(), ram_reserve_bytes_);
        constexpr double kPromptScaleTokens = 64.0;
        const float scale = (float) (kPromptScaleTokens / (double) tokens);
        const size_t n = hist.size();
        const bool have_res = host_res.size() == n;
        for (size_t i = 0; i < n; ++i) {
            const bool res = have_res && host_res[i] >= 0;
            const float add = scale * (float) hist[i] * (res ? kResidentReinforce : 1.0f);
            const float h = std::min(kHeatCap, sticky_heat_[i] * kPromptDecay + add);
            sticky_heat_[i] = h;
            victim_bonus_[i] = res ? std::min(max_bonus_, h * weight_) : 0.0f;
        }
        if (hit_samples_ > 0) hit_ewma_ *= kPromptHitRateDecay;
    }

    /// Refreshes `victim_bonus_` against current `host_res` (e.g. after swaps moved experts in/out of VRAM).
    void refresh_bonuses(std::span<const int32_t> host_res, bool ssd_active) {
        if (!ssd_active || sticky_heat_.empty() || host_res.size() != sticky_heat_.size()) return;
        for (size_t i = 0; i < sticky_heat_.size(); ++i)
            victim_bonus_[i] = host_res[i] >= 0 ? std::min(max_bonus_, sticky_heat_[i] * weight_) : 0.0f;
    }

    /// Empty span when `ssd_active == false` so 2-tier NVFP4 RAM ranking stays bit-exact and zero-overhead.
    std::span<const float> bonus_span(bool ssd_active) const {
        if (!ssd_active || victim_bonus_.empty()) return {};
        return victim_bonus_;
    }

    /// Caps per-round adaptive SSD swap bursts under `ram_reserve > 0` AND smoothly paces steady-state NVMe swap
    /// volume once live hit-rate observations (`hit_samples_ > 0`) confirm the hot working set is resident, preventing
    /// NVMe thermal throttling while preserving fast cold-start warmup and strict `<= max_ssd_swaps_` dual-GPU bounds.
    size_t effective_ssd_swap_cap(size_t cap, bool ssd_active) const {
        if (!ssd_active || cap == 0) return cap;
        size_t out = max_ssd_swaps_ > 0 ? std::min(cap, max_ssd_swaps_) : cap;
        if (hit_samples_ > 0) {
            if (max_ssd_swaps_ == 0) {
                if (hit_ewma_ >= kHitRateSaturatedThreshold) out = std::min<size_t>(out, 2);
                else if (hit_ewma_ >= kHitRateHotThreshold) out = std::min<size_t>(out, 4);
                else if (hit_ewma_ >= kHitRateWarmThreshold) out = std::min<size_t>(out, 8);
                else out = std::min<size_t>(out, 16);
            } else {
                if (hit_ewma_ >= kHitRateSaturatedThreshold) out = std::min<size_t>(out, 1);
                else if (hit_ewma_ >= kHitRateHotThreshold) out = std::min<size_t>(out, 2);
            }
        }
        return out;
    }

    /// A round's share of the swaps, and all it may take. Under `ram_reserve > 0` (`max_ssd_swaps_ > 0`), the SSD cap
    /// strictly bounds BOTH base and saturated rounds so dual-GPU SSD decode never overheats the NVMe or floods the bus.
    struct SwapBudget { size_t base, cap; };
    SwapBudget swap_budget(size_t swaps, size_t boost, bool saturated, bool ssd_active) const {
        const size_t raw_cap = saturated ? swaps * boost : swaps;
        const size_t cap = effective_ssd_swap_cap(raw_cap, ssd_active);
        const size_t base = std::min(swaps, cap);
        return {base, cap};
    }

    /// Back-to-back direct rounds run during cold warmup on unconstrained single-GPU hosts (`ram_reserve == 0`); once
    /// the working set is warm (`hit_ewma_ >= 0.75`) or under `--ram-reserve-mib > 0`, switch to the gentle 3-stage
    /// cadence so the NVMe stays cool and holds peak decode throughput instead of thermally throttling.
    bool direct_round(bool ssd_active, size_t swaps, bool exchanges) const {
        if (!ssd_active || max_ssd_swaps_ != 0 || exchanges) return false;
        if (hit_samples_ > 0) return hit_ewma_ < kHitRateWarmThreshold && swaps <= kWarmMaxDirectSwaps;
        return swaps <= kMaxDirectSwaps;
    }

    std::span<const float> sticky_heat() const { return sticky_heat_; }
    float weight() const { return weight_; }
    float max_bonus() const { return max_bonus_; }
    size_t max_ssd_swaps() const { return max_ssd_swaps_; }
    double hit_rate_ewma() const { return hit_ewma_; }
    uint64_t hit_samples() const { return hit_samples_; }

private:
    std::vector<float> sticky_heat_;
    std::vector<float> victim_bonus_;
    uint64_t ram_reserve_bytes_ = 0;
    float weight_ = kStickyWeightBase;
    float max_bonus_ = kMaxBonusBase;
    size_t max_ssd_swaps_ = 0;
    double hit_ewma_ = 0.0;
    uint64_t hit_samples_ = 0;
};

}  // namespace basalt::models::qwen4exp::serve

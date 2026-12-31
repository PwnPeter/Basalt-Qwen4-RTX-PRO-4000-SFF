// src/models/qwen4exp/prefill/io_budget_pacer.hpp - adaptive bus-friendly O_DIRECT I/O burst pacer for SSD expert
// streaming under shared-memory / dual-GPU hosts (`--ram-reserve-mib > 0`), preventing NVMe->LPDDR5X->PCIe bursts
// from saturating the shared memory fabric while keeping 100% NVFP4 RAM residency zero-overhead.
#pragma once

#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>

namespace basalt::prefill {

/// Reserve threshold separating standard host headroom (`--ram-reserve-mib 2048`) from explicit dual-GPU / iGPU
/// shared-RAM reservations (e.g. Strix Halo `--ram-reserve-mib 87040`).
inline constexpr uint64_t kDualGpuRamReserveThreshold = 8ull << 30;

/// Moderate bus-friendly defaults (`0 < ram_reserve <= 8 GiB`): smooths NVMe queue spikes without starving single-GPU.
inline constexpr uint64_t kModerateSsdMbps = 4800;
inline constexpr uint64_t kModerateBurstMiB = 16;
inline constexpr int kModerateIoThreads = 8;
inline constexpr int kModerateMaxL2Lookahead = 16;
inline constexpr int kModerateMaxSsdSwaps = 8;

/// Strict dual-GPU Infinity-Fabric-safe defaults (`ram_reserve > 8 GiB`): caps burst NVMe->LPDDR5X->PCIe traffic so
/// co-running iGPU decode retains healthy LPDDR5X bandwidth while streaming ~1,140 MXFP8 experts/s.
inline constexpr uint64_t kDualGpuSsdMbps = 2400;
inline constexpr uint64_t kDualGpuBurstMiB = 8;
inline constexpr int kDualGpuIoThreads = 4;
inline constexpr int kDualGpuMaxL2Lookahead = 6;
inline constexpr int kDualGpuMaxSsdSwaps = 4;

/// Maximum single sleep per blob so progress heartbeats and cancellations stay responsive even under tiny overrides.
inline constexpr uint64_t kMaxSinglePaceNs = 200ull * 1000000ull;   // 200 ms

struct IoBudgetConfig {
    uint64_t rate_bytes_per_sec = 0;   ///< 0 = unthrottled
    uint64_t burst_bytes = 0;          ///< token-bucket capacity (bytes)
    int max_io_threads = 16;           ///< concurrent O_DIRECT reader thread cap
    int max_l2_lookahead = 32;         ///< max layer L+1 file-backed lookahead slots
    int max_ssd_swaps_per_round = 0;   ///< 0 = uncapped; > 0 caps adaptive SSD swaps per round

    bool active() const { return rate_bytes_per_sec > 0; }
};

/// Resolves the effective O_DIRECT I/O pacing budget from `ram_reserve_bytes`, whether any file-backed experts exist
/// (`any_file`), and optional `--exp` tuning overrides (`flag_mbps < 0`: auto; `flag_mbps == 0`: explicit disable;
/// `flag_mbps > 0`: explicit MB/s ceiling).
/// When `any_file == false` (e.g. 100% NVFP4 RAM residency), ALWAYS returns an unthrottled no-op config.
inline IoBudgetConfig resolve_io_budget(uint64_t ram_reserve_bytes, bool any_file, double flag_mbps = -1.0,
                                        double flag_burst_mib = -1.0, int flag_threads = -1,
                                        int default_io_threads = 16, int default_l2_cap = 32) {
    IoBudgetConfig cfg;
    cfg.max_io_threads = std::max(1, default_io_threads);
    cfg.max_l2_lookahead = std::max(0, default_l2_cap);
    if (!any_file) return cfg;

    constexpr uint64_t kMB = 1000000ull;
    constexpr uint64_t kMiB = 1ull << 20;

    if (ram_reserve_bytes > kDualGpuRamReserveThreshold) {
        cfg.rate_bytes_per_sec = kDualGpuSsdMbps * kMB;
        cfg.burst_bytes = kDualGpuBurstMiB * kMiB;
        cfg.max_io_threads = std::min(cfg.max_io_threads, kDualGpuIoThreads);
        cfg.max_l2_lookahead = std::min(cfg.max_l2_lookahead, kDualGpuMaxL2Lookahead);
        cfg.max_ssd_swaps_per_round = kDualGpuMaxSsdSwaps;
    } else if (ram_reserve_bytes > 0) {
        cfg.rate_bytes_per_sec = kModerateSsdMbps * kMB;
        cfg.burst_bytes = kModerateBurstMiB * kMiB;
        cfg.max_io_threads = std::min(cfg.max_io_threads, kModerateIoThreads);
        cfg.max_l2_lookahead = std::min(cfg.max_l2_lookahead, kModerateMaxL2Lookahead);
        cfg.max_ssd_swaps_per_round = kModerateMaxSsdSwaps;
    }

    if (flag_mbps == 0.0) {
        cfg.rate_bytes_per_sec = 0;
        cfg.burst_bytes = 0;
    } else if (flag_mbps > 0.0) {
        cfg.rate_bytes_per_sec = (uint64_t) (flag_mbps * (double) kMB);
        if (cfg.burst_bytes == 0) cfg.burst_bytes = kDualGpuBurstMiB * kMiB;
    }
    if (flag_burst_mib > 0.0) {
        const uint64_t b = (uint64_t) (flag_burst_mib * (double) kMiB);
        cfg.burst_bytes = std::max<uint64_t>(b, 2ull * kMiB);
    }
    if (flag_threads > 0) {
        cfg.max_io_threads = std::clamp(flag_threads, 1, std::max(1, default_io_threads));
    }
    return cfg;
}

/// Decode-path O_DIRECT I/O defaults: unlike prefill (which streams whole layers + PCIe H2D DMA on every expert),
/// decode reads only CPU-missed experts directly into aligned CPU slabs via O_DIRECT (bypassing the OS page cache
/// to eliminate page-reclaim storms on shared-memory hosts). At 4800 MB/s (< 1.9% of Strix Halo's 256 GB/s LPDDR5X),
/// 4 parallel O_DIRECT threads sustain ~1,500 MXFP8 experts/s while preserving +0.5% dual-GPU coexistence headroom.
inline constexpr uint64_t kDecodeDualGpuSsdMbps = 4800;
inline constexpr uint64_t kDecodeDualGpuBurstMiB = 16;
inline constexpr int kDecodeDualGpuIoThreads = 4;
inline constexpr int kDecodeDualGpuMaxPrefetch = 4;

inline constexpr uint64_t kDecodeModerateSsdMbps = 6400;
inline constexpr uint64_t kDecodeModerateBurstMiB = 24;
inline constexpr int kDecodeModerateIoThreads = 6;
inline constexpr int kDecodeModerateMaxPrefetch = 4;

inline constexpr int kDecodeUncappedIoThreads = 8;
inline constexpr int kDecodeUncappedMaxPrefetch = 6;

struct DecodeIoBudgetConfig {
    uint64_t rate_bytes_per_sec = 0;   ///< 0 = unthrottled
    uint64_t burst_bytes = 0;          ///< token-bucket capacity (bytes)
    int max_io_threads = kDecodeUncappedIoThreads;
    int max_prefetch = kDecodeUncappedMaxPrefetch;

    bool active() const { return rate_bytes_per_sec > 0; }
    bool operator==(const DecodeIoBudgetConfig&) const = default;
    IoBudgetConfig to_io_budget() const {
        IoBudgetConfig c;
        c.rate_bytes_per_sec = rate_bytes_per_sec;
        c.burst_bytes = burst_bytes;
        c.max_io_threads = max_io_threads;
        return c;
    }
};

/// Resolves the decode-path O_DIRECT I/O budget from `ram_reserve_bytes`, `any_file`, and optional `--exp` tuning
/// overrides (`decode_ssd_io_mbps`, `decode_ssd_io_burst_mib`, `decode_ssd_io_threads`, `decode_ssd_prefetch`).
/// When `any_file == false` (NVFP4 100% RAM/VRAM), ALWAYS returns an unthrottled no-op config.
inline DecodeIoBudgetConfig resolve_decode_io_budget(uint64_t ram_reserve_bytes, bool any_file,
                                                     double flag_mbps = -1.0, double flag_burst_mib = -1.0,
                                                     int flag_threads = -1, int flag_prefetch = -1) {
    DecodeIoBudgetConfig cfg;
    if (!any_file) return cfg;

    constexpr uint64_t kMB = 1000000ull;
    constexpr uint64_t kMiB = 1ull << 20;

    if (ram_reserve_bytes > kDualGpuRamReserveThreshold) {
        cfg.rate_bytes_per_sec = kDecodeDualGpuSsdMbps * kMB;
        cfg.burst_bytes = kDecodeDualGpuBurstMiB * kMiB;
        cfg.max_io_threads = kDecodeDualGpuIoThreads;
        cfg.max_prefetch = kDecodeDualGpuMaxPrefetch;
    } else if (ram_reserve_bytes > 0) {
        cfg.rate_bytes_per_sec = kDecodeModerateSsdMbps * kMB;
        cfg.burst_bytes = kDecodeModerateBurstMiB * kMiB;
        cfg.max_io_threads = kDecodeModerateIoThreads;
        cfg.max_prefetch = kDecodeModerateMaxPrefetch;
    }

    if (flag_mbps == 0.0) {
        cfg.rate_bytes_per_sec = 0;
        cfg.burst_bytes = 0;
    } else if (flag_mbps > 0.0) {
        cfg.rate_bytes_per_sec = (uint64_t) (flag_mbps * (double) kMB);
        if (cfg.burst_bytes == 0) cfg.burst_bytes = kDecodeDualGpuBurstMiB * kMiB;
    }
    if (flag_burst_mib > 0.0) {
        const uint64_t b = (uint64_t) (flag_burst_mib * (double) kMiB);
        cfg.burst_bytes = std::max<uint64_t>(b, 2ull * kMiB);
    }
    if (flag_threads > 0) {
        cfg.max_io_threads = std::clamp(flag_threads, 1, kDecodeUncappedIoThreads);
    }
    if (flag_prefetch >= 0) {
        cfg.max_prefetch = std::clamp(flag_prefetch, 0, kDecodeUncappedMaxPrefetch);
    }
    return cfg;
}

/// Thread-safe token-bucket I/O burst pacer with zero-overhead fast bypass when disabled and deterministic time
/// injection (`reserve_delay_ns`) for host CPU unit testing.
class IoBudgetPacer {
public:
    void configure(const IoBudgetConfig& cfg) {
        std::lock_guard<std::mutex> lk(mu_);
        const bool changed = cfg.rate_bytes_per_sec != cfg_.rate_bytes_per_sec ||
                             cfg.burst_bytes != cfg_.burst_bytes;
        cfg_ = cfg;
        enabled_.store(cfg.active(), std::memory_order_release);
        if (changed) {
            tokens_ = (double) std::max<uint64_t>(cfg.burst_bytes, 1ull << 20);
            started_ = false;
        }
    }

    bool active() const { return enabled_.load(std::memory_order_acquire); }

    /// Computes and reserves the wait duration (ns) required before issuing a `bytes`-sized I/O at `now_ns`.
    /// Thread-safe; refills tokens smoothly up to `burst_bytes` and advances the virtual clock for concurrent readers.
    uint64_t reserve_delay_ns(uint64_t bytes, uint64_t now_ns) {
        if (bytes == 0 || !enabled_.load(std::memory_order_acquire)) return 0;
        std::lock_guard<std::mutex> lk(mu_);
        if (!cfg_.active()) return 0;
        const double rate = (double) cfg_.rate_bytes_per_sec;
        const double burst = (double) std::max<uint64_t>(cfg_.burst_bytes, bytes);
        // Readers sample the clock before taking the mutex. A late arrival cannot refund the burst.
        if (!started_) {
            started_ = true;
            last_ns_ = now_ns;
            tokens_ = burst;
        } else if (now_ns > last_ns_) {
            const double elapsed_s = (double) (now_ns - last_ns_) * 1e-9;
            tokens_ = std::min(burst, tokens_ + elapsed_s * rate);
            last_ns_ = now_ns;
        }
        tokens_ -= (double) bytes;
        uint64_t wait_ns = 0;
        if (tokens_ < 0.0) {
            const double deficit_ns = (-tokens_ / rate) * 1e9;
            wait_ns = deficit_ns >= (double) kMaxSinglePaceNs ? kMaxSinglePaceNs : (uint64_t) deficit_ns;
        }
        paced_ops_.fetch_add(1, std::memory_order_relaxed);
        paced_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        if (wait_ns > 0) paced_wait_ns_.fetch_add(wait_ns, std::memory_order_relaxed);
        return wait_ns;
    }

    /// Real-clock pacer invoked immediately before an O_DIRECT file read (`jb.fd >= 0`).
    uint64_t pace(uint64_t bytes) {
        if (bytes == 0 || !enabled_.load(std::memory_order_relaxed)) return 0;
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        const uint64_t now_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        const uint64_t wait_ns = reserve_delay_ns(bytes, now_ns);
        if (wait_ns > 0) std::this_thread::sleep_for(std::chrono::nanoseconds(wait_ns));
        return wait_ns;
    }

    uint64_t paced_bytes() const { return paced_bytes_.load(std::memory_order_relaxed); }
    uint64_t paced_ops() const { return paced_ops_.load(std::memory_order_relaxed); }
    uint64_t paced_wait_ns() const { return paced_wait_ns_.load(std::memory_order_relaxed); }

    void reset_stats() {
        paced_bytes_.store(0, std::memory_order_relaxed);
        paced_ops_.store(0, std::memory_order_relaxed);
        paced_wait_ns_.store(0, std::memory_order_relaxed);
    }

private:
    std::mutex mu_;
    IoBudgetConfig cfg_{};
    std::atomic<bool> enabled_{false};
    double tokens_ = 0.0;
    uint64_t last_ns_ = 0;
    bool started_ = false;
    std::atomic<uint64_t> paced_bytes_{0};
    std::atomic<uint64_t> paced_ops_{0};
    std::atomic<uint64_t> paced_wait_ns_{0};
};

}  // namespace basalt::prefill

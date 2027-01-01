// src/models/qwen4exp/prefill/ssd_direct_reader.hpp - lock-free async DirectFile (io_uring fixed-file) sliding-window
// reader for file-backed MXFP8 SSD prefill staging and lookahead prefetch, plus LBA ordering helpers.
//
// Zero CUDA dependency so the full async batching, multi-fd switching, cancellation draining, and IoBudgetPacer
// behavior can be verified directly by host CPU unit tests.
#pragma once

#include "io_budget_pacer.hpp"

#include "basalt/core/staged_read.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

namespace basalt::prefill::detail {

/// Conservative default aggregate in-flight aligned byte ceiling for SSD O_DIRECT prefill/lookahead reads.
/// Bounds total concurrently submitted NVMe bytes across all active SQEs (preventing up to 32 x 16 MiB = 512 MiB
/// uncapped blk-mq queue saturation) while allowing runtime qualification sweeps via BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB.
inline constexpr size_t kDefaultPrefillMaxInflightBytes = 96u << 20;
inline constexpr size_t kMaxPrefillInflightCapMiB = 4096u;
static_assert(kDefaultPrefillMaxInflightBytes > 0 &&
                  kDefaultPrefillMaxInflightBytes <= (size_t{kMaxPrefillInflightCapMiB} << 20),
              "default SSD prefill inflight byte ceiling must stay enabled and bounded");

/// Parses `BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB` deterministically:
/// - null / empty / invalid -> `kDefaultPrefillMaxInflightBytes` (96 MiB, default ON)
/// - "0", "unlimited", "off", "none", "inf" (case-insensitive, trimmed) -> `SIZE_MAX` (uncapped)
/// - positive integer N -> `clamp(N, 1, 4096) << 20`
inline size_t resolve_prefill_max_inflight_bytes(const char* raw) {
    if (raw == nullptr) return kDefaultPrefillMaxInflightBytes;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw == '\0') return kDefaultPrefillMaxInflightBytes;
    std::string tok;
    while (*raw != '\0' && !std::isspace(static_cast<unsigned char>(*raw))) {
        tok.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*raw))));
        ++raw;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    if (*raw != '\0') return kDefaultPrefillMaxInflightBytes;
    if (tok == "0" || tok == "unlimited" || tok == "off" || tok == "none" || tok == "inf") return SIZE_MAX;
    uint64_t val = 0;
    for (char ch : tok) {
        if (ch < '0' || ch > '9') return kDefaultPrefillMaxInflightBytes;
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (val >= kMaxPrefillInflightCapMiB || val > (UINT64_MAX - digit) / 10u) {
            val = kMaxPrefillInflightCapMiB;
        } else {
            val = val * 10u + digit;
        }
    }
    if (val == 0) return SIZE_MAX;
    const size_t clamped = static_cast<size_t>(std::min<uint64_t>(val, kMaxPrefillInflightCapMiB));
    return clamped << 20;
}

/// Runtime resolver reading `BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB` (prefill/lookahead ONLY; never applied to decode).
inline size_t prefill_max_inflight_bytes() {
    return resolve_prefill_max_inflight_bytes(std::getenv("BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB"));
}

/// Thread-safe aggregate aligned in-flight byte ledger shared across concurrent prefill/lookahead O_DIRECT lanes.
/// Guarantees oversized single-request progress (`bytes > cap`) whenever aggregate in-flight bytes drain to 0, and
/// wakes blocked waiters cleanly on every release or cancellation notification.
class PrefillInflightBudget {
public:
    bool try_reserve(size_t bytes, size_t cap, bool allow_oversized) {
        if (bytes == 0) return true;
        std::lock_guard<std::mutex> lk(mu_);
        if (cap == SIZE_MAX || (used_ <= cap && bytes <= cap - used_) || (allow_oversized && used_ == 0)) {
            used_ += bytes;
            if (used_ > peak_) peak_ = used_;
            return true;
        }
        return false;
    }

    bool wait_reserve(size_t bytes, size_t cap, bool allow_oversized, const std::atomic<bool>& abort_flag) {
        if (bytes == 0) return !abort_flag.load(std::memory_order_acquire);
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            if (abort_flag.load(std::memory_order_acquire)) return false;
            if (cap == SIZE_MAX || (used_ <= cap && bytes <= cap - used_) || (allow_oversized && used_ == 0)) {
                used_ += bytes;
                if (used_ > peak_) peak_ = used_;
                return true;
            }
            cv_.wait_for(lk, std::chrono::milliseconds(5));
        }
    }

    void release(size_t bytes) {
        if (bytes == 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            used_ = used_ >= bytes ? used_ - bytes : 0;
        }
        cv_.notify_all();
    }

    void notify_all() {
        {
            std::lock_guard<std::mutex> lk(mu_);
        }
        cv_.notify_all();
    }

    size_t used() const {
        std::lock_guard<std::mutex> lk(mu_);
        return used_;
    }

    size_t peak() const {
        std::lock_guard<std::mutex> lk(mu_);
        return peak_;
    }

    void reset_peak() {
        std::lock_guard<std::mutex> lk(mu_);
        peak_ = used_;
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    size_t used_ = 0;
    size_t peak_ = 0;
};

/// Process-wide prefill/lookahead in-flight byte ledger shared by main prefill, lookahead prefetch, and ahead_stager.
inline PrefillInflightBudget& shared_prefill_inflight_budget() {
    static PrefillInflightBudget budget;
    return budget;
}

/// Computes an index permutation ordering `jobs[0..n)` by ascending `(fd, off, original_index)` so NVMe SSD reads
/// stream sequentially across contiguous LBAs without altering non-file jobs' relative order.
template <class JobT>
inline std::vector<size_t> order_jobs_by_lba(const JobT* jobs, size_t n) {
    std::vector<size_t> ord(n);
    std::iota(ord.begin(), ord.end(), size_t{0});
    if (jobs == nullptr || n <= 1) return ord;
    std::stable_sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
        const bool fa = jobs[a].fd >= 0;
        const bool fb = jobs[b].fd >= 0;
        if (fa != fb) return fa;   // file-backed jobs grouped first for contiguous NVMe submission
        if (!fa) return a < b;
        if (jobs[a].fd != jobs[b].fd) return jobs[a].fd < jobs[b].fd;
        if (jobs[a].off != jobs[b].off) return jobs[a].off < jobs[b].off;
        return a < b;
    });
    return ord;
}

/// Per-(fd, file_identity) pool of async `DirectFile` handles (`io_uring` + `IOSQE_FIXED_FILE` + optional
/// `IORING_OP_READ_FIXED` on Linux; thread-pool `pread` on other POSIX platforms) with a lock-free sliding-window
/// batch driver and optional contiguous-LBA multi-expert read coalescing.
class PrefillDirectReader {
public:
    static constexpr int kMaxInflight = 32;
    static constexpr int kMaxCoalesceCount = 4;
    static constexpr size_t kMaxCoalesceBytes = 16u << 20;
    static constexpr size_t kMaxCoalesceGap = core::kStageAlign;
    static constexpr size_t kDefaultMaxInflightBytes = kDefaultPrefillMaxInflightBytes;

    struct CoalescePolicy {
        size_t slot_stride = 0;                 ///< > 0 enables coalescing over contiguous slab slots spaced by stride
        int ring_depth = 0;                     ///< > 0 prevents coalescing across ring wrap-around (`j % ring_depth`)
        int max_count = kMaxCoalesceCount;
        size_t max_bytes = kMaxCoalesceBytes;
        size_t max_gap = kMaxCoalesceGap;
    };

    struct CoalescedRun {
        int count = 0;
        uint64_t off_aligned = 0;
        size_t read_len = 0;
        size_t need_bytes = 0;
        size_t head_offsets[kMaxCoalesceCount]{};
    };

    struct Stats {
        uint64_t direct_reads = 0;
        uint64_t fallback_reads = 0;
        uint64_t batches_submitted = 0;
        uint64_t coalesced_runs = 0;
        uint64_t coalesced_jobs = 0;
        int peak_inflight = 0;
        size_t peak_inflight_bytes = 0;
        uint64_t inflight_cap_waits = 0;
    };

    /// Pure deterministic planner for coalescing consecutive file-backed jobs into one aligned direct read over a
    /// contiguous slab (`dsts[m] == dsts[0] + m * slot_stride`). Returns `count == 0` if job `start_j` is invalid.
    template <class JobT>
    static CoalescedRun plan_coalesced_run(const JobT* jobs, int start_j, int n, int fd, uint8_t* const* dsts,
                                           int avail_dsts, const CoalescePolicy& pol,
                                           size_t max_bytes_cap = SIZE_MAX) {
        CoalescedRun plan{};
        if (jobs == nullptr || start_j < 0 || start_j >= n || fd < 0 || dsts == nullptr || avail_dsts <= 0 ||
            dsts[0] == nullptr) {
            return plan;
        }
        constexpr size_t kAlign = core::kStageAlign;
        const auto& j0 = jobs[start_j];
        if (j0.fd != fd || j0.bytes == 0 || j0.bytes > UINT32_MAX - 2 * kAlign ||
            j0.off > (uint64_t) INT64_MAX - j0.bytes) {
            return plan;
        }
        const uint64_t off0 = j0.off & ~(uint64_t) (kAlign - 1);
        const size_t head0 = (size_t) (j0.off - off0);
        const size_t need0 = head0 + j0.bytes;
        const size_t len0 = core::round_up_align(need0);
        const size_t pad0 = (-(uintptr_t) dsts[0]) & (kAlign - 1);

        plan.count = 1;
        plan.off_aligned = off0;
        plan.need_bytes = need0;
        plan.read_len = len0;
        plan.head_offsets[0] = head0;
        if (pol.slot_stride == 0 || pol.max_count <= 1) return plan;

        const size_t run_byte_cap = std::min(pol.max_bytes, max_bytes_cap);
        int lim = std::min({avail_dsts, pol.max_count, kMaxCoalesceCount, n - start_j});
        if (pol.ring_depth > 0) lim = std::min(lim, pol.ring_depth - (start_j % pol.ring_depth));
        uint64_t prev_end = j0.off + j0.bytes;
        for (int m = 1; m < lim; ++m) {
            if (dsts[m] != dsts[0] + (size_t) m * pol.slot_stride) break;
            const auto& jm = jobs[start_j + m];
            if (jm.fd != fd || jm.bytes == 0 || jm.off > (uint64_t) INT64_MAX - jm.bytes) break;
            if (jm.off < prev_end || jm.off - prev_end > pol.max_gap) break;
            const uint64_t cand_end = jm.off + jm.bytes;
            if (cand_end < off0 || cand_end - off0 > (uint64_t) (UINT32_MAX - kAlign)) break;
            const size_t cand_need = (size_t) (cand_end - off0);
            const size_t cand_len = core::round_up_align(cand_need);
            if (cand_len > run_byte_cap) break;
            if (pad0 + cand_len > (size_t) (m + 1) * pol.slot_stride) break;
            plan.head_offsets[m] = (size_t) (jm.off - off0);
            plan.need_bytes = cand_need;
            plan.read_len = cand_len;
            plan.count = m + 1;
            prev_end = cand_end;
        }
        return plan;
    }

    PrefillDirectReader() = default;
    ~PrefillDirectReader() { clear(); }
    PrefillDirectReader(const PrefillDirectReader&) = delete;
    PrefillDirectReader& operator=(const PrefillDirectReader&) = delete;

    /// Registers one page-aligned host slab for `IORING_OP_READ_FIXED` on all open and future `DirectFile` handles.
    /// Callers must call `unregister_buffers()` or `clear()` before freeing the slab memory.
    void register_buffer(void* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        for (const auto& b : reg_bufs_)
            if (b.base == base && b.length == bytes) return;
        reg_bufs_.push_back(platform::FixedBuffer{base, bytes});
        for (auto& e : entries_)
            if (e.file && e.file->is_open()) (void) e.file->register_buffers(reg_bufs_.data(), reg_bufs_.size());
    }

    void unregister_buffers() {
        for (auto& e : entries_)
            if (e.file && e.file->is_open()) e.file->unregister_buffers();
        reg_bufs_.clear();
    }

    void clear() {
        unregister_buffers();
        entries_.clear();
    }

    size_t open_files() const { return entries_.size(); }

    /// Streams `jobs[0..n)` through `DirectFile::submit_batch` + `wait` keeping up to `max_inflight` async reads in
    /// flight simultaneously.
    /// - `acquire_slot(int j, bool block)` returns an unaligned or aligned destination buffer of at least
    ///   `jobs[j].bytes + 3 * kStageAlign` bytes, or `nullptr` if non-blocking and slot is busy, or cancelled.
    /// - `publish_slot(int j, const uint8_t* data)` publishes the completed read pointer for job `j`.
    /// - `fallback_read(int j, uint8_t* dst)` handles non-file jobs or direct-read fallbacks and returns the pointer.
    template <class JobT, class AcquireFn, class PublishFn, class FallbackFn>
    Stats run(const JobT* jobs, int n, int max_inflight, IoBudgetPacer& pacer, const std::atomic<bool>& abort_flag,
              AcquireFn acquire_slot, PublishFn publish_slot, FallbackFn fallback_read,
              size_t max_burst_bytes = SIZE_MAX, size_t max_inflight_bytes = kDefaultMaxInflightBytes,
              PrefillInflightBudget* shared_budget = nullptr) {
        return run_coalesced(jobs, n, max_inflight, pacer, abort_flag, std::move(acquire_slot),
                             std::move(publish_slot), std::move(fallback_read), max_burst_bytes, CoalescePolicy{},
                             [](int, int) {}, max_inflight_bytes, shared_budget);
    }

    /// Coalescing variant: merges up to `coalesce.max_count` consecutive contiguous-LBA jobs sharing `cur_fd` into a
    /// single aligned direct read across adjacent slab slots (`dst[m] == dst[0] + m * slot_stride`). Calls
    /// `on_span(job0, count)` strictly before publishing `job0..job0+count-1` so callers can hold all `count` ring
    /// slots until the last job's downstream H2D DMA is queued. Enforces `max_inflight_bytes` (`0` = `SIZE_MAX`
    /// unlimited) across all simultaneously active aligned SQEs (and across concurrent prefill lanes when
    /// `shared_budget` is provided), while guaranteeing oversized single-request progress.
    template <class JobT, class AcquireFn, class PublishFn, class FallbackFn, class SpanFn>
    Stats run_coalesced(const JobT* jobs, int n, int max_inflight, IoBudgetPacer& pacer,
                        const std::atomic<bool>& abort_flag, AcquireFn acquire_slot, PublishFn publish_slot,
                        FallbackFn fallback_read, size_t max_burst_bytes, const CoalescePolicy& coalesce,
                        SpanFn on_span, size_t max_inflight_bytes = kDefaultMaxInflightBytes,
                        PrefillInflightBudget* shared_budget = nullptr) {
        Stats st{};
        if (jobs == nullptr || n <= 0) return st;
        const int win = std::clamp(max_inflight, 1, kMaxInflight);
        const size_t burst_cap = max_burst_bytes > 0 ? max_burst_bytes : SIZE_MAX;
        const size_t inflight_cap = max_inflight_bytes > 0 ? max_inflight_bytes : SIZE_MAX;
        PrefillInflightBudget local_budget;
        PrefillInflightBudget& budget = shared_budget != nullptr ? *shared_budget : local_budget;

        struct Slot {
            bool active = false;
            int job0 = -1;
            int count = 0;
            uint8_t* raw_dsts[kMaxCoalesceCount]{};
            uint8_t* aligned_dst = nullptr;
            size_t head_offsets[kMaxCoalesceCount]{};
            size_t need_bytes = 0;
            size_t read_len = 0;
            uint64_t off_aligned = 0;
        };
        Slot slots[kMaxInflight]{};
        int in_flight = 0;
        size_t local_inflight_bytes = 0;
        int cur_fd = -1;
        Entry* cur_entry = nullptr;

        auto take_slot = [&]() -> int {
            for (int s = 0; s < win; ++s)
                if (!slots[s].active) return s;
            return -1;
        };

        auto fallback_slot = [&](const Slot& sl) {
            if (abort_flag.load(std::memory_order_acquire)) return;
            for (int m = 0; m < sl.count; ++m) {
                const uint8_t* fb = fallback_read(sl.job0 + m, sl.raw_dsts[m]);
                ++st.fallback_reads;
                on_span(sl.job0 + m, 1);
                publish_slot(sl.job0 + m, fb);
            }
        };

        auto reap = [&](bool block_for_one, bool drain_all) {
            if (cur_entry == nullptr || !cur_entry->file || in_flight == 0) return;
            platform::Completion comps[kMaxInflight];
            while (in_flight > 0) {
                const int timeout_ms = (drain_all || block_for_one) ? -1 : 0;
                const int got = cur_entry->file->wait(comps, in_flight, timeout_ms);
                if (got <= 0) {
                    if (got == 0 && !drain_all && !block_for_one) break;
                    // Fatal wait failure: close the handle first so the kernel cannot write into buffers after return.
                    cur_entry->file->close();
                    cur_entry->identity.clear();
                    for (int s = 0; s < win; ++s) {
                        if (!slots[s].active) continue;
                        const Slot sl = slots[s];
                        slots[s].active = false;
                        --in_flight;
                        local_inflight_bytes =
                            local_inflight_bytes >= sl.read_len ? local_inflight_bytes - sl.read_len : 0;
                        budget.release(sl.read_len);
                        fallback_slot(sl);
                    }
                    break;
                }
                for (int k = 0; k < got; ++k) {
                    const auto& c = comps[k];
                    if (c.tag >= (uint64_t) win || !slots[c.tag].active) continue;
                    const Slot sl = slots[c.tag];
                    slots[c.tag].active = false;
                    --in_flight;
                    local_inflight_bytes =
                        local_inflight_bytes >= sl.read_len ? local_inflight_bytes - sl.read_len : 0;
                    budget.release(sl.read_len);
                    if (!cur_entry->direct)
                        platform::advise_dontneed(cur_fd, sl.off_aligned, sl.read_len);
                    if (abort_flag.load(std::memory_order_acquire)) continue;
                    if (c.ok && c.bytes >= sl.need_bytes) {
                        st.direct_reads += (uint64_t) sl.count;
                        if (sl.count > 1) {
                            ++st.coalesced_runs;
                            st.coalesced_jobs += (uint64_t) sl.count;
                        }
                        on_span(sl.job0, sl.count);
                        for (int m = 0; m < sl.count; ++m)
                            publish_slot(sl.job0 + m, sl.aligned_dst + sl.head_offsets[m]);
                    } else {
                        fallback_slot(sl);
                    }
                }
                if (!drain_all) break;
            }
        };

        platform::ReadRequest reqs[kMaxInflight];
        int req_slots[kMaxInflight];
        int next_j = 0;

        while (next_j < n) {
            if (abort_flag.load(std::memory_order_acquire)) break;

            // Opportunistically collect any ready completions before trying to fill the window.
            if (in_flight > 0) reap(/*block_for_one=*/false, /*drain_all=*/false);

            // Handle non-file jobs immediately when their destination slot is available.
            if (jobs[next_j].fd < 0) {
                uint8_t* dst = acquire_slot(next_j, /*block=*/in_flight == 0);
                if (dst == nullptr) {
                    if (in_flight > 0) {
                        reap(/*block_for_one=*/true, /*drain_all=*/false);
                        continue;
                    }
                    break;
                }
                const uint8_t* data = fallback_read(next_j, dst);
                ++st.fallback_reads;
                on_span(next_j, 1);
                publish_slot(next_j, data);
                ++next_j;
                continue;
            }

            // Switching backing file descriptor: drain current file's in-flight reads before switching handle.
            if (jobs[next_j].fd != cur_fd) {
                if (in_flight > 0) reap(/*block_for_one=*/true, /*drain_all=*/true);
                cur_fd = jobs[next_j].fd;
                cur_entry = open_or_get(cur_fd, win);
            }

            // If DirectFile could not open this backing fd, fall back synchronously for this job.
            if (cur_entry == nullptr || !cur_entry->file || !cur_entry->file->is_open()) {
                uint8_t* dst = acquire_slot(next_j, /*block=*/true);
                if (dst == nullptr) break;
                const uint8_t* data = fallback_read(next_j, dst);
                ++st.fallback_reads;
                on_span(next_j, 1);
                publish_slot(next_j, data);
                ++next_j;
                continue;
            }

            // Assemble a batch of consecutive file-backed jobs sharing `cur_fd` up to remaining window, burst cap,
            // and aggregate in-flight aligned byte ceiling.
            int nb = 0;
            size_t batch_bytes = 0;
            bool hit_inflight_cap = false;
            while (next_j < n && in_flight + nb < win && jobs[next_j].fd == cur_fd &&
                   !abort_flag.load(std::memory_order_acquire)) {
                const auto& jb = jobs[next_j];
                constexpr size_t kAlign = core::kStageAlign;
                const uint64_t off_aligned = jb.off & ~(uint64_t) (kAlign - 1);
                const size_t head = (size_t) (jb.off - off_aligned);
                const bool valid_span = jb.bytes > 0 && jb.bytes <= UINT32_MAX - 2 * kAlign &&
                                        jb.off <= (uint64_t) INT64_MAX - jb.bytes;
                const size_t read_len = valid_span ? core::round_up_align(head + jb.bytes) : 0;
                const bool must_block = (in_flight == 0 && nb == 0);
                if (!valid_span) {
                    uint8_t* dst = acquire_slot(next_j, must_block);
                    if (dst == nullptr) {
                        if (must_block) next_j = n;
                        break;
                    }
                    const uint8_t* data = fallback_read(next_j, dst);
                    ++st.fallback_reads;
                    on_span(next_j, 1);
                    publish_slot(next_j, data);
                    ++next_j;
                    continue;
                }
                if (nb > 0 && burst_cap != SIZE_MAX && batch_bytes + read_len > burst_cap) break;

                // Ordering invariant (deadlock freedom): never hold `budget` bytes while blocking on `acquire_slot`.
                // When `must_block` is true we hold 0 in-flight bytes, so acquire the ring slot first, then reserve
                // from `budget` (allowing oversized single requests once aggregate in-flight drains to 0). When
                // `must_block` is false both operations are non-blocking: reserve first so ring slots are untouched
                // when capped, and release immediately if `acquire_slot` returns busy.
                uint8_t* dst = nullptr;
                if (must_block) {
                    dst = acquire_slot(next_j, /*block=*/true);
                    if (dst == nullptr) {
                        next_j = n;
                        break;
                    }
                    if (!budget.try_reserve(read_len, inflight_cap, /*allow_oversized=*/true)) {
                        ++st.inflight_cap_waits;
                        if (!budget.wait_reserve(read_len, inflight_cap, /*allow_oversized=*/true, abort_flag)) {
                            next_j = n;
                            break;
                        }
                    }
                } else {
                    if (!budget.try_reserve(read_len, inflight_cap, /*allow_oversized=*/false)) {
                        hit_inflight_cap = true;
                        break;
                    }
                    dst = acquire_slot(next_j, /*block=*/false);
                    if (dst == nullptr) {
                        budget.release(read_len);
                        break;
                    }
                }

                const size_t pad = (-(uintptr_t) dst) & (kAlign - 1);
                uint8_t* aligned_dst = dst + pad;

                // Attempt to coalesce adjacent contiguous-LBA jobs onto adjacent slab slots into one SQE.
                Slot sl{};
                sl.active = true;
                sl.job0 = next_j;
                sl.count = 1;
                sl.raw_dsts[0] = dst;
                sl.aligned_dst = aligned_dst;
                sl.head_offsets[0] = head;
                sl.need_bytes = head + jb.bytes;
                sl.read_len = read_len;
                sl.off_aligned = off_aligned;

                uint8_t* deferred_dst = nullptr;
                int deferred_job = -1;
                if (coalesce.slot_stride > 0 && coalesce.max_count > 1 &&
                    (inflight_cap == SIZE_MAX || read_len < inflight_cap)) {
                    const size_t rem_burst =
                        burst_cap != SIZE_MAX ? (burst_cap > batch_bytes ? burst_cap - batch_bytes : 0) : SIZE_MAX;
                    const size_t run_cap = std::min({coalesce.max_bytes, rem_burst, inflight_cap});
                    int lim = std::min({coalesce.max_count, kMaxCoalesceCount, n - next_j});
                    if (coalesce.ring_depth > 0) lim = std::min(lim, coalesce.ring_depth - (next_j % coalesce.ring_depth));
                    uint64_t prev_end = jb.off + jb.bytes;
                    for (int m = 1; m < lim; ++m) {
                        if (abort_flag.load(std::memory_order_acquire)) break;
                        const auto& jm = jobs[next_j + m];
                        if (jm.fd != cur_fd || jm.bytes == 0 || jm.off > (uint64_t) INT64_MAX - jm.bytes) break;
                        if (jm.off < prev_end || jm.off - prev_end > coalesce.max_gap) break;
                        const uint64_t cand_end = jm.off + jm.bytes;
                        if (cand_end < off_aligned || cand_end - off_aligned > (uint64_t) (UINT32_MAX - kAlign)) break;
                        const size_t cand_need = (size_t) (cand_end - off_aligned);
                        const size_t cand_len = core::round_up_align(cand_need);
                        if (cand_len > run_cap) {
                            if (inflight_cap != SIZE_MAX && cand_len > inflight_cap) hit_inflight_cap = true;
                            break;
                        }
                        if (pad + cand_len > (size_t) (m + 1) * coalesce.slot_stride) break;
                        const size_t delta = cand_len > sl.read_len ? cand_len - sl.read_len : 0;
                        if (delta > 0 && !budget.try_reserve(delta, inflight_cap, /*allow_oversized=*/false)) {
                            hit_inflight_cap = true;
                            break;
                        }
                        uint8_t* dst_m = acquire_slot(next_j + m, /*block=*/false);
                        if (dst_m == nullptr) {
                            if (delta > 0) budget.release(delta);
                            break;
                        }
                        if (dst_m != dst + (size_t) m * coalesce.slot_stride) {
                            // Non-contiguous fallback slot: release extra reservation and handle standalone below.
                            if (delta > 0) budget.release(delta);
                            deferred_dst = dst_m;
                            deferred_job = next_j + m;
                            break;
                        }
                        sl.raw_dsts[m] = dst_m;
                        sl.head_offsets[m] = (size_t) (jm.off - off_aligned);
                        sl.need_bytes = cand_need;
                        sl.read_len = cand_len;
                        sl.count = m + 1;
                        prev_end = cand_end;
                    }
                }

                const int sid = take_slot();
                if (sid < 0) {
                    budget.release(sl.read_len);
                    break;
                }
                slots[sid] = sl;
                reqs[nb] = platform::ReadRequest{sl.off_aligned, sl.aligned_dst, (uint32_t) sl.read_len, (uint64_t) sid};
                req_slots[nb] = sid;
                batch_bytes += sl.read_len;
                ++nb;
                next_j += sl.count;
                if (deferred_dst != nullptr) {
                    const uint8_t* fb = fallback_read(deferred_job, deferred_dst);
                    ++st.fallback_reads;
                    on_span(deferred_job, 1);
                    publish_slot(deferred_job, fb);
                    ++next_j;
                }
            }

            if (nb > 0 && abort_flag.load(std::memory_order_acquire)) {
                for (int i = 0; i < nb; ++i) {
                    const int sid = req_slots[i];
                    budget.release(slots[sid].read_len);
                    slots[sid].active = false;
                }
                break;
            }

            if (nb > 0) {
                pacer.pace(batch_bytes);
                std::string err;
                const size_t accepted = cur_entry->file->submit_batch(reqs, (size_t) nb, err);
                if (accepted > 0) {
                    ++st.batches_submitted;
                    for (size_t i = 0; i < accepted; ++i)
                        local_inflight_bytes += slots[req_slots[i]].read_len;
                    in_flight += (int) accepted;
                    st.peak_inflight = std::max(st.peak_inflight, in_flight);
                    st.peak_inflight_bytes = std::max(st.peak_inflight_bytes, local_inflight_bytes);
                }
                for (size_t i = accepted; i < (size_t) nb; ++i) {
                    const int sid = req_slots[i];
                    const Slot sl = slots[sid];
                    slots[sid].active = false;
                    budget.release(sl.read_len);
                    fallback_slot(sl);
                }
            } else if (in_flight > 0) {
                // Window full, aggregate in-flight byte ceiling reached, or destination ring slot held by GPU DMA.
                if (hit_inflight_cap) ++st.inflight_cap_waits;
                reap(/*block_for_one=*/true, /*drain_all=*/false);
            }
        }

        // Always drain every submitted read before returning so no in-flight I/O can touch caller buffers afterwards.
        if (in_flight > 0) reap(/*block_for_one=*/true, /*drain_all=*/true);
        return st;
    }

private:
    struct Entry {
        int fd = -1;
        std::string identity;
        int depth = 0;
        bool direct = false;
        std::unique_ptr<platform::DirectFile> file;
    };

    Entry* open_or_get(int fd, int depth) {
        if (fd < 0) return nullptr;
        std::string id;
        const bool has_id = platform::file_identity(fd, id);
        auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.fd == fd; });
        if (it != entries_.end() && has_id && !id.empty() && it->identity == id && it->file && it->file->is_open() &&
            it->depth >= depth) {
            return &(*it);
        }
        if (it == entries_.end()) {
            entries_.push_back(Entry{fd, {}, 0, false, nullptr});
            it = entries_.end() - 1;
        }
        if (!it->file) it->file = std::make_unique<platform::DirectFile>();
        std::string err;
        if (!it->file->open("prefill experts", err, depth, platform::FileCache::Bypass, fd)) {
            it->file->close();
            it->identity.clear();
            it->depth = 0;
            it->direct = false;
            return nullptr;
        }
        if (!reg_bufs_.empty()) (void) it->file->register_buffers(reg_bufs_.data(), reg_bufs_.size());
        it->identity = has_id ? std::move(id) : std::string{};
        it->depth = depth;
        it->direct = it->file->bypasses_cache();
        return &(*it);
    }

    std::vector<Entry> entries_;
    std::vector<platform::FixedBuffer> reg_bufs_;
};

}  // namespace basalt::prefill::detail

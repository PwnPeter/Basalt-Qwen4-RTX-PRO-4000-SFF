// src/models/qwen4exp/prefill/ssd_direct_reader.hpp - lock-free async DirectFile (io_uring fixed-file) sliding-window
// reader for file-backed MXFP8 SSD prefill staging and lookahead prefetch, plus LBA ordering helpers.
//
// Zero CUDA dependency so the full async batching, multi-fd switching, cancellation draining, and IoBudgetPacer
// behavior can be verified directly by host CPU unit tests.
#pragma once

#include "io_budget_pacer.hpp"

#include "basalt/core/staged_read.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace basalt::prefill::detail {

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

/// Per-(fd, file_identity) pool of async `DirectFile` handles (`io_uring` + `IOSQE_FIXED_FILE` on Linux; thread-pool
/// `pread` on other POSIX platforms) with a lock-free sliding-window batch driver.
class PrefillDirectReader {
public:
    static constexpr int kMaxInflight = 32;

    struct Stats {
        uint64_t direct_reads = 0;
        uint64_t fallback_reads = 0;
        uint64_t batches_submitted = 0;
        int peak_inflight = 0;
    };

    PrefillDirectReader() = default;
    ~PrefillDirectReader() { clear(); }
    PrefillDirectReader(const PrefillDirectReader&) = delete;
    PrefillDirectReader& operator=(const PrefillDirectReader&) = delete;

    void clear() {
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
              size_t max_burst_bytes = SIZE_MAX) {
        Stats st{};
        if (jobs == nullptr || n <= 0) return st;
        const int win = std::clamp(max_inflight, 1, kMaxInflight);
        const size_t burst_cap = max_burst_bytes > 0 ? max_burst_bytes : SIZE_MAX;

        struct Slot {
            bool active = false;
            int job = -1;
            uint8_t* raw_dst = nullptr;
            uint8_t* aligned_dst = nullptr;
            size_t head = 0;
            size_t bytes = 0;
            size_t read_len = 0;
            uint64_t off_aligned = 0;
        };
        Slot slots[kMaxInflight]{};
        int in_flight = 0;
        int cur_fd = -1;
        Entry* cur_entry = nullptr;

        auto take_slot = [&]() -> int {
            for (int s = 0; s < win; ++s)
                if (!slots[s].active) return s;
            return -1;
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
                        if (!abort_flag.load(std::memory_order_acquire)) {
                            const uint8_t* fb = fallback_read(sl.job, sl.raw_dst);
                            ++st.fallback_reads;
                            publish_slot(sl.job, fb);
                        }
                    }
                    break;
                }
                for (int k = 0; k < got; ++k) {
                    const auto& c = comps[k];
                    if (c.tag >= (uint64_t) win || !slots[c.tag].active) continue;
                    const Slot sl = slots[c.tag];
                    slots[c.tag].active = false;
                    --in_flight;
                    if (!cur_entry->direct)
                        platform::advise_dontneed(cur_fd, sl.off_aligned, sl.read_len);
                    if (abort_flag.load(std::memory_order_acquire)) continue;
                    if (c.ok && c.bytes >= sl.head + sl.bytes) {
                        ++st.direct_reads;
                        publish_slot(sl.job, sl.aligned_dst + sl.head);
                    } else {
                        const uint8_t* fb = fallback_read(sl.job, sl.raw_dst);
                        ++st.fallback_reads;
                        publish_slot(sl.job, fb);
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
                publish_slot(next_j, data);
                ++next_j;
                continue;
            }

            // Assemble a batch of consecutive file-backed jobs sharing `cur_fd` up to remaining window and burst cap.
            int nb = 0;
            size_t batch_bytes = 0;
            while (next_j < n && in_flight + nb < win && jobs[next_j].fd == cur_fd &&
                   !abort_flag.load(std::memory_order_acquire)) {
                const auto& jb = jobs[next_j];
                constexpr size_t kAlign = core::kStageAlign;
                const uint64_t off_aligned = jb.off & ~(uint64_t) (kAlign - 1);
                const size_t head = (size_t) (jb.off - off_aligned);
                const bool valid_span = jb.bytes > 0 && jb.bytes <= UINT32_MAX - 2 * kAlign &&
                                        jb.off <= (uint64_t) INT64_MAX - jb.bytes;
                const size_t read_len = valid_span ? core::round_up_align(head + jb.bytes) : 0;
                if (nb > 0 && valid_span && burst_cap != SIZE_MAX && batch_bytes + read_len > burst_cap) break;
                const bool must_block = (in_flight == 0 && nb == 0);
                uint8_t* dst = acquire_slot(next_j, must_block);
                if (dst == nullptr) {
                    if (must_block) {
                        // Ring cancelled while blocking on slot acquisition.
                        next_j = n;
                    }
                    break;
                }
                const size_t pad = (-(uintptr_t) dst) & (kAlign - 1);
                uint8_t* aligned_dst = dst + pad;
                if (!valid_span) {
                    const uint8_t* data = fallback_read(next_j, dst);
                    ++st.fallback_reads;
                    publish_slot(next_j, data);
                    ++next_j;
                    continue;
                }
                const int sid = take_slot();
                if (sid < 0) break;
                slots[sid] = Slot{true, next_j, dst, aligned_dst, head, jb.bytes, read_len, off_aligned};
                reqs[nb] = platform::ReadRequest{off_aligned, aligned_dst, (uint32_t) read_len, (uint64_t) sid};
                req_slots[nb] = sid;
                batch_bytes += read_len;
                ++nb;
                ++next_j;
            }

            if (nb > 0) {
                pacer.pace(batch_bytes);
                std::string err;
                const size_t accepted = cur_entry->file->submit_batch(reqs, (size_t) nb, err);
                if (accepted > 0) {
                    ++st.batches_submitted;
                    in_flight += (int) accepted;
                    st.peak_inflight = std::max(st.peak_inflight, in_flight);
                }
                for (size_t i = accepted; i < (size_t) nb; ++i) {
                    const int sid = req_slots[i];
                    const Slot sl = slots[sid];
                    slots[sid].active = false;
                    if (!abort_flag.load(std::memory_order_acquire)) {
                        const uint8_t* fb = fallback_read(sl.job, sl.raw_dst);
                        ++st.fallback_reads;
                        publish_slot(sl.job, fb);
                    }
                }
            } else if (in_flight > 0) {
                // Window full or next destination ring slot still held by GPU DMA: wait for 1+ completions.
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
        it->identity = has_id ? std::move(id) : std::string{};
        it->depth = depth;
        it->direct = it->file->bypasses_cache();
        return &(*it);
    }

    std::vector<Entry> entries_;
};

}  // namespace basalt::prefill::detail

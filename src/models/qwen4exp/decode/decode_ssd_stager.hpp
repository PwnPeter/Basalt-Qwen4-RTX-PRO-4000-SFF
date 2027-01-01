// src/models/qwen4exp/decode/decode_ssd_stager.hpp - coalesced O_DIRECT reads of SSD experts on their way to VRAM slots:
// the adaptive promotions' batched queue and the double-buffered waves of a cache regrow.
#pragma once

#include "../prefill/io_budget_pacer.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/staged_read.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <thread>
#include <vector>

namespace basalt::core {

inline prefill::DecodeIoBudgetConfig decode_io_budget() {
    return basalt::prefill::resolve_decode_io_budget(
        basalt::platform::ram_reserve(), /*any_file=*/true,
        exp_flag("decode_ssd_io_mbps", -1.0),
        exp_flag("decode_ssd_io_burst_mib", -1.0),
        (int) exp_flag("decode_ssd_io_threads", -1.0));
}

/// Whether slots that come back read their file-only experts past the OS file cache: VRAM does not hold every expert, and
/// the host keeps RAM for another program.
inline bool refills_direct(bool all_in_vram) {
    return !all_in_vram && basalt::platform::ram_reserve() > basalt::platform::kDefaultRamReserveBytes;
}

struct SsdExpertReq {
    int32_t expert = -1;
    int fd = -1;
    uint64_t off = 0;
    size_t bytes = 0;
    const uint8_t* fallback_blob = nullptr;
};

struct CoalescedSpan {
    int fd = -1;
    uint64_t off = 0;
    size_t total_bytes = 0;
    int first_item = 0;
    int count = 0;
};

/// Sorts `reqs[0..n)` by `(fd, off, expert)` for ascending NVMe LBA order and coalesces adjacent contiguous file
/// extents (`cur.fd == next.fd && cur.off + cur.total_bytes == next.off && total + next.bytes <= max_span_bytes`)
/// into single O_DIRECT pread spans. Returns the number of spans written to `out_spans[0..max_spans)`.
inline int coalesce_ssd_extents(SsdExpertReq* reqs, int n, size_t max_span_bytes,
                                CoalescedSpan* out_spans, int max_spans) {
    if (reqs == nullptr || out_spans == nullptr || n <= 0 || max_spans <= 0) return 0;
    std::sort(reqs, reqs + n, [](const SsdExpertReq& a, const SsdExpertReq& b) {
        if (a.fd != b.fd) return a.fd < b.fd;
        if (a.off != b.off) return a.off < b.off;
        return a.expert < b.expert;
    });
    int ns = 0;
    int i = 0;
    while (i < n && ns < max_spans) {
        CoalescedSpan sp;
        sp.fd = reqs[i].fd;
        sp.off = reqs[i].off;
        sp.total_bytes = reqs[i].bytes;
        sp.first_item = i;
        sp.count = 1;
        ++i;
        while (i < n && sp.fd >= 0 && reqs[i].fd == sp.fd && reqs[i].bytes > 0 &&
               reqs[i].off - sp.off == sp.total_bytes &&
               sp.total_bytes <= max_span_bytes && reqs[i].bytes <= max_span_bytes - sp.total_bytes) {
            sp.total_bytes += reqs[i].bytes;
            ++sp.count;
            ++i;
        }
        out_spans[ns++] = sp;
    }
    return ns;
}

// One queue per issuing worker. DirectFile keeps a registered file on Linux and a pread pool without io_uring.
class DecodeReadQueue {
public:
    static constexpr int kDepth = prefill::kDecodeUncappedIoThreads;
    static constexpr int kMaxCoalesceCount = 4;
    static constexpr size_t kMaxCoalesceBytes = 16u << 20;

    struct Read {
        uint8_t* dst;
        uint64_t off;
        size_t bytes;
    };

    struct Slot {
        int fd;
        Read read;
        int index;
    };

    /// Registers a page-aligned host slab for Linux `io_uring` `IORING_OP_READ_FIXED`. Callers must call
    /// `unregister_buffers()` or `clear()` before freeing registered memory.
    void register_buffer(void* base, size_t bytes) {
        if (base == nullptr || bytes == 0) return;
        for (const auto& b : reg_bufs_)
            if (b.base == base && b.length == bytes) return;
        reg_bufs_.push_back(platform::FixedBuffer{base, bytes});
        if (file_ && file_->is_open()) (void) file_->register_buffers(reg_bufs_.data(), reg_bufs_.size());
    }

    void unregister_buffers() {
        if (file_ && file_->is_open()) file_->unregister_buffers();
        reg_bufs_.clear();
    }

    void clear() {
        unregister_buffers();
        if (file_) file_->close();
        identity_.clear();
        depth_ = 0;
        direct_ = false;
    }

    /// Sorts the I/O requests by ascending `(fd, off)` for sequential NVMe LBAs while preserving each slot's owner.
    /// When `coalesce_slot_stride > 0`, adjacent contiguous-LBA requests whose destination buffers are contiguous at
    /// `coalesce_slot_stride` are coalesced into one aligned direct read (up to 4 slots / 16 MiB).
    template<class Complete>
    void run_ordered(Slot* slots, int count, const prefill::DecodeIoBudgetConfig& cfg, prefill::IoBudgetPacer& pacer,
                     Complete complete, size_t coalesce_slot_stride = 0) {
        if (count <= 0 || count > kDepth) return;
        std::sort(slots, slots + count, [](const Slot& a, const Slot& b) {
            return a.fd != b.fd ? a.fd < b.fd : a.read.off < b.read.off;
        });
        struct RunSpan {
            int first = 0;
            int count = 0;
            uint64_t off0 = 0;
        };
        Read reads[kDepth];
        RunSpan spans[kDepth];
        for (int first = 0; first < count;) {
            const int fd = slots[first].fd;
            int group_end = first;
            while (group_end < count && slots[group_end].fd == fd) ++group_end;
            int n_reads = 0;
            for (int at = first; at < group_end;) {
                const Read& r0 = slots[at].read;
                uint64_t off0 = r0.off;
                uint64_t prev_end = r0.off + r0.bytes;
                size_t total_bytes = r0.bytes;
                int span_n = 1;
                if (coalesce_slot_stride > 0 && r0.dst != nullptr && r0.bytes > 0) {
                    const uint64_t off0_aligned = off0 & ~(uint64_t) (kStageAlign - 1);
                    const size_t pad0 = (-(uintptr_t) r0.dst) & (kStageAlign - 1);
                    while (span_n < kMaxCoalesceCount && at + span_n < group_end) {
                        const Read& rm = slots[at + span_n].read;
                        if (rm.dst != r0.dst + (size_t) span_n * coalesce_slot_stride) break;
                        if (rm.bytes == 0 || rm.off < prev_end || rm.off - prev_end > kStageAlign) break;
                        const uint64_t cand_end = rm.off + rm.bytes;
                        if (cand_end < off0_aligned || cand_end - off0_aligned > UINT32_MAX - kStageAlign) break;
                        const size_t cand_span = (size_t) (cand_end - off0);
                        const size_t cand_read = round_up_align((size_t) (cand_end - off0_aligned));
                        if (cand_read > kMaxCoalesceBytes) break;
                        if (pad0 + cand_read > (size_t) (span_n + 1) * coalesce_slot_stride) break;
                        total_bytes = cand_span;
                        prev_end = cand_end;
                        ++span_n;
                    }
                }
                reads[n_reads] = {r0.dst, off0, total_bytes};
                spans[n_reads] = {at, span_n, off0};
                ++n_reads;
                at += span_n;
            }
            run(fd, reads, n_reads, cfg, pacer, [](int) { return true; },
                [&](int i, const uint8_t* data, bool) {
                    const RunSpan& sp = spans[i];
                    for (int m = 0; m < sp.count; ++m) {
                        const Slot& sl = slots[sp.first + m];
                        complete(sl.index, data + (sl.read.off - sp.off0));
                    }
                });
            first = group_end;
        }
    }

    // Reads have aligned destinations with space for both rounded ends. Even a single large extent can fill the queue.
    template<class Wanted, class Complete>
    int run(int fd, const Read* reads, int count, const prefill::DecodeIoBudgetConfig& cfg, prefill::IoBudgetPacer& pacer,
             Wanted wanted, Complete complete) {
        const int depth = std::clamp(cfg.max_io_threads, 1, kDepth);
        if (count <= 0 || count > kDepth) return 0;
        if (!open(fd, depth)) return 0;
        int peak = 0;
        const size_t burst = cfg.active() ? std::max<size_t>(kStageAlign, cfg.burst_bytes / kStageAlign * kStageAlign)
                                          : SIZE_MAX;
        platform::ReadRequest batch[kDepth];
        int owner[kDepth];
        size_t need[kDepth], remaining[kDepth];
        int n = 0;
        size_t total = 0;
        auto submit = [&] {
            pacer.pace(total);
            std::string err;
            const int accepted = (int) file_->submit_batch(batch, n, err);
            peak = std::max(peak, accepted);
            platform::Completion done[kDepth];
            for (int left = accepted; left > 0;) {
                const int got = file_->wait(done, left, -1);
                if (got <= 0) {
                    file_->close();   // drain accepted buffers before handing the slab back
                    return false;
                }
                for (int j = 0; j < got; ++j) {
                    const auto& c = done[j];
                    if (!c.ok || c.bytes < need[c.tag]) continue;
                    // Publish each span independently, after all its parts (in any order) have landed.
                    const int i = owner[c.tag];
                    remaining[i] -= need[c.tag];
                    if (remaining[i] != 0) continue;
                    const Read& r = reads[i];
                    const size_t head = r.off % kStageAlign;
                    if (!direct_) platform::advise_dontneed(fd, r.off - head, round_up_align(head + r.bytes));
                    complete(i, r.dst + head, direct_);
                }
                left -= got;
            }
            n = 0;
            total = 0;
            return true;
        };
        for (int i = 0; i < count; ++i) {
            const Read& r = reads[i];
            if (!wanted(i) || !r.dst || !r.bytes || r.bytes > UINT32_MAX - 2 * kStageAlign ||
                r.off > INT64_MAX - r.bytes) continue;
            const size_t head = r.off % kStageAlign;
            const size_t len = round_up_align(head + r.bytes);
            const int parts = std::max(1, depth / count + (i < depth % count));
            const size_t chunk = std::max<size_t>(256 << 10, round_up_align((len + parts - 1) / parts));
            remaining[i] = head + r.bytes;
            for (size_t pos = 0; pos < len;) {
                const size_t take = std::min({len - pos, chunk, burst});
                if (n == depth || total > burst - take) {
                    if (!submit()) return peak;
                    if (!wanted(i)) break;
                }
                owner[n] = i;
                need[n] = std::min(take, head + r.bytes - pos);
                batch[n] = {r.off - head + pos, r.dst + pos, (uint32_t) take, (uint64_t) n};
                ++n;
                total += take;
                pos += take;
            }
        }
        if (n) submit();
        return peak;
    }

private:
    bool open(int fd, int depth) {
        std::string id, err;
        if (fd < 0) return false;
        // A platform without a stable identity can still reopen the supplied handle for this batch.
        if (platform::file_identity(fd, id) && file_ && file_->is_open() && identity_ == id && depth_ == depth)
            return true;
        if (!file_) file_ = std::make_unique<platform::DirectFile>();
        if (!file_->open("decode experts", err, depth, platform::FileCache::Bypass, fd)) return false;
        if (!reg_bufs_.empty()) (void) file_->register_buffers(reg_bufs_.data(), reg_bufs_.size());
        identity_ = std::move(id);
        depth_ = depth;
        direct_ = file_->bypasses_cache();
        return true;
    }

    std::unique_ptr<platform::DirectFile> file_;
    std::vector<platform::FixedBuffer> reg_bufs_;
    std::string identity_;
    int depth_ = 0;
    bool direct_ = false;
};

/// Two banks of aligned slabs and one reader thread: a caller uploads one bank while the next wave reads into the other.
class DecodeSsdStager {
public:
    static constexpr int kWaveSlots = 4;

    DecodeSsdStager() = default;
    ~DecodeSsdStager() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (reader_.joinable()) reader_.join();
        waves_.clear();
        promotions.clear();
        free_banks();
    }
    DecodeSsdStager(const DecodeSsdStager&) = delete;
    DecodeSsdStager& operator=(const DecodeSsdStager&) = delete;

    /// Lazily allocates the 4 KiB-aligned wave slabs and starts the reader thread.
    /// Safe to call repeatedly; allocates 0 bytes until the first refill from the SSD.
    bool configure(size_t max_blob_bytes, const basalt::prefill::DecodeIoBudgetConfig& cfg) {
        if (max_blob_bytes == 0 || max_blob_bytes > UINT32_MAX - 2 * kStageAlign) return false;
        std::unique_lock<std::mutex> lk(mu_);
        if (configured() && max_blob_bytes <= max_blob_bytes_ && io_cfg_ == cfg) return true;
        cv_.wait(lk, [&] { return reading_ < 0; });
        const size_t stride = basalt::core::staged_buffer_bytes(max_blob_bytes);
        if (bank_[0] == nullptr || stride > slot_stride_) {
            waves_.unregister_buffers();
            free_banks();
            for (uint8_t*& bank : bank_) {
                bank = (uint8_t*) platform::DirectFile::alloc_aligned((size_t) kWaveSlots * stride);
                if (bank == nullptr) { free_banks(); return false; }
            }
            slot_stride_ = stride;
            waves_.register_buffer(bank_[0], (size_t) kWaveSlots * slot_stride_);
            waves_.register_buffer(bank_[1], (size_t) kWaveSlots * slot_stride_);
        }
        max_blob_bytes_ = std::max(max_blob_bytes_, max_blob_bytes);
        io_cfg_ = cfg;
        pacer_.configure(cfg.to_io_budget());
        if (!reader_.joinable()) reader_ = std::thread([this] { read_waves(); });
        return true;
    }

    // Only the adaptive worker issues promotions. Its queue and the waves share one token bucket.
    DecodeReadQueue promotions;
    prefill::IoBudgetPacer& pacer() { return pacer_; }

    int max_io_threads() const { return io_cfg_.max_io_threads; }
    bool configured() const { return bank_[0] != nullptr; }

    /// Starts a coalesced O_DIRECT wave read of up to `kWaveSlots` experts into `bank_[bank_idx & 1]`, after the wave
    /// before it has landed.
    void start_wave(int bank_idx, const SsdExpertReq* reqs, int n) {
        const int b = bank_idx & 1;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return reading_ < 0; });
        Wave& w = wave_[b];
        w.n_items = bank_[b] != nullptr ? std::clamp(n, 0, kWaveSlots) : 0;
        w.n_spans = 0;
        if (w.n_items == 0) return;
        for (int i = 0; i < w.n_items; ++i) {
            w.items[i] = reqs[i];
            w.ptrs[i] = nullptr;
        }
        w.n_spans = coalesce_ssd_extents(w.items, w.n_items, (size_t) w.n_items * max_blob_bytes_, w.spans, kWaveSlots);
        reading_ = b;
        lk.unlock();
        cv_.notify_all();
    }

    /// Waits for `bank_[bank_idx & 1]`'s O_DIRECT wave read to complete and returns resolved pointer for each expert.
    int wait_wave(int bank_idx, SsdExpertReq* out_items, const uint8_t** out_ptrs) {
        const int b = bank_idx & 1;
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return reading_ != b; });
        const Wave& w = wave_[b];
        for (int i = 0; i < w.n_items; ++i) {
            out_items[i] = w.items[i];
            out_ptrs[i] = w.ptrs[i] != nullptr ? w.ptrs[i] : w.items[i].fallback_blob;
        }
        return w.n_items;
    }

    /// Reads `reqs` wave by wave. `upload(items, blobs, n)` gets each wave as it lands and returns once its bank may be
    /// read into again; the next wave is reading into the other bank meanwhile. False at the first short read or failed
    /// upload.
    template<class Upload>
    bool stream(const SsdExpertReq* reqs, size_t n, Upload upload) {
        const auto width = [&](size_t i) { return (int) std::min<size_t>(kWaveSlots, n - i); };
        if (n > 0) start_wave(0, reqs, width(0));
        for (size_t i = 0; i < n; i += kWaveSlots) {
            const int b = (int) (i / kWaveSlots) & 1;
            SsdExpertReq items[kWaveSlots];
            const uint8_t* blobs[kWaveSlots];
            const int got = wait_wave(b, items, blobs);
            if (i + kWaveSlots < n) start_wave(b ^ 1, reqs + i + kWaveSlots, width(i + kWaveSlots));
            if (got != width(i) || std::find(blobs, blobs + got, nullptr) != blobs + got || !upload(items, blobs, got))
                return false;
        }
        return true;
    }

    uint64_t direct_reads() const { return direct_reads_.load(std::memory_order_relaxed); }
    uint64_t buffered_fallbacks() const { return buffered_fallbacks_.load(std::memory_order_relaxed); }
    uint64_t coalesced_spans() const { return coalesced_spans_.load(std::memory_order_relaxed); }

private:
    struct Wave {
        SsdExpertReq items[kWaveSlots]{};
        CoalescedSpan spans[kWaveSlots]{};
        const uint8_t* ptrs[kWaveSlots]{};
        int n_items = 0;
        int n_spans = 0;
    };

    void free_banks() {
        for (uint8_t*& bank : bank_) {
            if (bank != nullptr) platform::DirectFile::free_aligned(bank);
            bank = nullptr;
        }
        slot_stride_ = 0;
    }

    void read_spans(Wave& w, uint8_t* bank) {
        static_assert(kWaveSlots <= DecodeReadQueue::kDepth);
        for (int first = 0; first < w.n_spans;) {
            DecodeReadQueue::Read reads[kWaveSlots]{};
            const int fd = w.spans[first].fd;
            int n = 0;
            for (; first + n < w.n_spans && w.spans[first + n].fd == fd; ++n) {
                const CoalescedSpan& sp = w.spans[first + n];
                const size_t cap = (size_t) sp.count * slot_stride_;
                if (sp.total_bytes <= cap - kStageAlign)
                    reads[n] = {bank + (size_t) sp.first_item * slot_stride_, sp.off, sp.total_bytes};
            }
            waves_.run(fd, reads, n, io_cfg_, pacer_, [](int) { return true; }, [&](int i, const uint8_t* base, bool direct) {
                const CoalescedSpan& sp = w.spans[first + i];
                (direct ? direct_reads_ : buffered_fallbacks_).fetch_add(1, std::memory_order_relaxed);
                if (sp.count > 1) coalesced_spans_.fetch_add(1, std::memory_order_relaxed);
                for (int k = sp.first_item; k < sp.first_item + sp.count; ++k)
                    w.ptrs[k] = base + (w.items[k].off - sp.off);
            });
            first += n;
        }
    }

    void read_waves() {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            cv_.wait(lk, [&] { return quit_ || reading_ >= 0; });
            if (quit_) return;
            const int b = reading_;
            lk.unlock();
            read_spans(wave_[b], bank_[b]);   // the callers touch neither until `reading_` clears
            lk.lock();
            reading_ = -1;
            cv_.notify_all();
        }
    }

    std::mutex mu_;
    std::condition_variable cv_;
    basalt::prefill::DecodeIoBudgetConfig io_cfg_{};
    basalt::prefill::IoBudgetPacer pacer_{};
    DecodeReadQueue waves_;
    uint8_t* bank_[2] = {nullptr, nullptr};
    size_t slot_stride_ = 0;
    size_t max_blob_bytes_ = 0;
    Wave wave_[2];
    int reading_ = -1;   ///< the bank being read, or -1
    bool quit_ = false;
    std::thread reader_;

    std::atomic<uint64_t> direct_reads_{0};
    std::atomic<uint64_t> buffered_fallbacks_{0};
    std::atomic<uint64_t> coalesced_spans_{0};
};

}  // namespace basalt::core

// src/models/qwen4exp/decode/decode_ssd_stager.hpp - double-buffered coalesced O_DIRECT stager and speculative
// next-layer NVMe prefetcher for CPU-missed SSD experts during decode.
#pragma once

#include "cpu_warm_policy.hpp"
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
        (int) exp_flag("decode_ssd_io_threads", -1.0),
        (int) exp_flag("decode_ssd_prefetch", -1.0));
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

    struct Read {
        uint8_t* dst;
        uint64_t off;
        size_t bytes;
    };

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
        identity_ = std::move(id);
        depth_ = depth;
        direct_ = file_->bypasses_cache();
        return true;
    }

    std::unique_ptr<platform::DirectFile> file_;
    std::string identity_;
    int depth_ = 0;
    bool direct_ = false;
};

/// The verifier publishes the current activation and the next layer's residency before dispatch.
struct NextLayerPredict {
    using ScoreSliceFn = void (*)(void* ctx, int layer, int n_tok, const uint8_t* xq,
                                  int e0, int e1, float* logits, const std::atomic<bool>& stop);
    using ResolveExtentFn = bool (*)(void* ctx, int layer, int expert, SsdExpertReq& out);

    int layer = -1;
    int n_tok = 0;
    int n_expert = 0;
    int k = 0;
    const uint8_t* xq = nullptr;
    const int32_t* res0 = nullptr;
    const int32_t* res1 = nullptr;
    ScoreSliceFn score_slice = nullptr;
    void* score_ctx = nullptr;
    ResolveExtentFn resolve_extent = nullptr;
    void* resolve_ctx = nullptr;
};

class DecodeSsdStager {
public:
    static constexpr int kWaveSlots = 4;
    static constexpr int kMaxPrefetchSlots = basalt::prefill::kDecodeUncappedMaxPrefetch;
    static constexpr int kMaxWorkers = basalt::prefill::kDecodeUncappedIoThreads;

    struct PreparedPrefetch {
        struct Hit {
            int32_t expert = -1;
            const uint8_t* ptr = nullptr;
        };
        struct Pending {
            int32_t expert = -1;
            int pre_idx = -1;
        };
        Hit ready[kMaxPrefetchSlots];
        int n_ready = 0;
        Pending pending[kMaxPrefetchSlots];
        int n_pending = 0;
    };

    DecodeSsdStager() = default;
    ~DecodeSsdStager() { shutdown(); }
    DecodeSsdStager(const DecodeSsdStager&) = delete;
    DecodeSsdStager& operator=(const DecodeSsdStager&) = delete;

    /// Lazily allocates 4 KiB-aligned wave/prefetch slabs and spawns persistent I/O reader threads.
    /// Safe to call repeatedly; allocates 0 bytes until the first SSD expert miss occurs.
    bool configure(size_t max_blob_bytes, const basalt::prefill::DecodeIoBudgetConfig& cfg) {
        std::lock_guard<std::mutex> lk(api_mu_);
        return configure_locked(max_blob_bytes, cfg);
    }

    // Only the adaptive worker issues promotions. Its queue and demand share one token bucket.
    DecodeReadQueue promotions;
    prefill::IoBudgetPacer& pacer() { return pacer_; }

    // Only keep ids, never an address into a mapping. Demand rechecks the pages even after a hot prediction.
    void remember_hot(int layer, const std::vector<int32_t>& ids) {
        std::lock_guard<std::mutex> lk(api_mu_);
        if (layer < 0 || (ids.empty() && (size_t) layer >= hot_.size())) return;
        wait_active_done();
        if ((size_t) layer >= hot_.size()) hot_.resize((size_t) layer + 1);
        hot_[layer] = ids;
    }

    bool was_hot(int layer, int32_t expert) const {
        if ((size_t) layer >= hot_.size()) return false;
        const auto& ids = hot_[layer];
        return std::find(ids.begin(), ids.end(), expert) != ids.end();
    }

    int max_prefetch() const { return io_cfg_.max_prefetch; }
    int max_io_threads() const { return io_cfg_.max_io_threads; }
    bool configured() const { return bank_[0] != nullptr; }

    /// Arms a predictive next-layer descriptor (called by Verifier before `pool(...)` for layer `l`).
    void arm_next_layer(const NextLayerPredict& pred) {
        std::lock_guard<std::mutex> lk(api_mu_);
        armed_ = pred;
    }

    void disarm_next_layer() {
        std::lock_guard<std::mutex> lk(api_mu_);
        armed_ = NextLayerPredict{};
    }

    bool is_prefetching_layer(int layer) const {
        const int state = pre_state_.load(std::memory_order_acquire);
        return (state == kPreScoring || state == kPrePublished) && pre_layer_.load(std::memory_order_acquire) == layer;
    }

    bool has_active_prefetch() const {
        return pre_state_.load(std::memory_order_acquire) != kPreIdle ||
               active_workers_.load(std::memory_order_acquire) != 0;
    }

    /// Launches non-blocking coalesced O_DIRECT prefetch reads for `layer` into `pre_bank_` (called by CpuWarm).
    void start_prefetch(int layer, const SsdExpertReq* reqs, int n,
                        size_t max_blob_bytes, const basalt::prefill::DecodeIoBudgetConfig& cfg) {
        if (reqs == nullptr || n <= 0 || cfg.max_prefetch <= 0) return;
        std::lock_guard<std::mutex> lk(api_mu_);
        cancel_prefetch_locked();
        if (!configure_locked(max_blob_bytes, cfg) || pre_bank_ == nullptr) return;
        const int take = std::min({n, io_cfg_.max_prefetch, pre_cap_});
        if (take <= 0) return;
        for (int i = 0; i < take; ++i) pre_items_[i] = reqs[i];
        pre_n_items_ = take;
        pre_n_spans_ = coalesce_ssd_extents(pre_items_, pre_n_items_, (size_t) take * max_blob_bytes_,
                                            pre_spans_, kMaxPrefetchSlots);
        for (int i = 0; i < pre_n_items_; ++i) pre_ptrs_[i] = nullptr;
        for (int s = 0; s < pre_n_spans_; ++s) pre_span_done_[s].store(0, std::memory_order_relaxed);
        pre_layer_.store(layer, std::memory_order_release);
        pre_cancel_.store(false, std::memory_order_release);
        pre_keep_mask_.store(~uint32_t{0}, std::memory_order_release);
        pre_state_.store(kPrePublished, std::memory_order_release);
        launch_task_locked(TaskKind::PrefetchSpans, 1);
    }

    bool trigger_armed_prefetch() {
        std::lock_guard<std::mutex> lk(api_mu_);
        return launch_predict_locked(false);
    }

private:
    bool launch_predict_locked(bool with_wave) {
        if (armed_.layer < 0 || armed_.score_slice == nullptr || armed_.resolve_extent == nullptr ||
            pre_bank_ == nullptr || io_cfg_.max_prefetch <= 0 || pre_cap_ <= 0)
            return false;
        wait_active_done();
        pred_job_ = armed_;
        armed_ = NextLayerPredict{};
        const size_t need_logits = (size_t) pred_job_.n_tok * (size_t) pred_job_.n_expert;
        if (pre_logits_.size() < need_logits) pre_logits_.assign(need_logits, 0.0f);
        pre_n_items_ = 0;
        pre_n_spans_ = 0;
        score_arrive_.store(0, std::memory_order_relaxed);
        pre_layer_.store(pred_job_.layer, std::memory_order_release);
        pre_cancel_.store(false, std::memory_order_release);
        pre_keep_mask_.store(~uint32_t{0}, std::memory_order_release);
        pre_state_.store(kPreScoring, std::memory_order_release);
        const int W = active_io_threads();
        score_workers_ = with_wave ? std::max(1, W - 1) : W;
        launch_task_locked(with_wave ? TaskKind::WavePredict : TaskKind::PrefetchPredict, W);
        return true;
    }

public:
    /// Intersects any active prefetch for `layer` against `needed_experts[0..n_needed)`, cancels unrouted prefetch
    /// spans immediately, and reports already-ready vs still-in-flight matched experts in `out`.
    void prepare_layer(int layer, const int32_t* needed_experts, int n_needed, PreparedPrefetch& out) {
        out.n_ready = 0;
        out.n_pending = 0;
        std::lock_guard<std::mutex> lk(api_mu_);
        if (pre_layer_.load(std::memory_order_acquire) != layer ||
            pre_state_.load(std::memory_order_acquire) == kPreIdle) {
            cancel_prefetch_locked();
            return;
        }
        int st = pre_state_.load(std::memory_order_acquire);
        if (st == kPreScoring) {
            // Atomically claim kPreScoring -> kPreCancelled BEFORE setting pre_cancel_ so a worker that already
            // transitioned to kPrePublished can never spuriously observe pre_cancel_ == true.
            if (pre_state_.compare_exchange_strong(st, kPreCancelled, std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
                pre_cancel_.store(true, std::memory_order_release);
                wait_active_done();
                pre_state_.store(kPreIdle, std::memory_order_release);
                pre_layer_.store(-1, std::memory_order_release);
                return;
            }
        }
        if (st != kPrePublished) {
            wait_active_done();
            pre_state_.store(kPreIdle, std::memory_order_release);
            pre_layer_.store(-1, std::memory_order_release);
            return;
        }
        auto is_needed = [&](int32_t e) {
            for (int i = 0; i < n_needed; ++i)
                if (needed_experts[i] == e) return true;
            return false;
        };
        uint32_t keep_mask = 0;
        for (int s = 0; s < pre_n_spans_; ++s) {
            const CoalescedSpan& sp = pre_spans_[s];
            for (int k = 0; k < sp.count; ++k) {
                if (is_needed(pre_items_[sp.first_item + k].expert)) {
                    keep_mask |= (1u << (unsigned) s);
                    break;
                }
            }
        }
        pre_keep_mask_.store(keep_mask, std::memory_order_release);
        if (keep_mask == 0) {
            pre_cancel_.store(true, std::memory_order_release);
            wait_active_done();
            pre_state_.store(kPreIdle, std::memory_order_release);
            pre_layer_.store(-1, std::memory_order_release);
            return;
        }
        for (int s = 0; s < pre_n_spans_; ++s) {
            if ((keep_mask & (1u << (unsigned) s)) == 0u) continue;
            const CoalescedSpan& sp = pre_spans_[s];
            const bool done = pre_span_done_[s].load(std::memory_order_acquire) != 0;
            for (int k = 0; k < sp.count; ++k) {
                const int idx = sp.first_item + k;
                const int32_t e = pre_items_[idx].expert;
                if (!is_needed(e)) continue;
                if (done) {
                    const uint8_t* ptr = pre_ptrs_[idx] != nullptr ? pre_ptrs_[idx] : pre_items_[idx].fallback_blob;
                    out.ready[out.n_ready++] = {e, ptr};
                } else {
                    out.pending[out.n_pending++] = {e, idx};
                }
            }
        }
    }

    /// Waits for all matched in-flight `pre_bank_` reads to finish and resolves `pending` expert pointers.
    void wait_prefetch_done(const PreparedPrefetch& prep, const uint8_t** out_pending_ptrs) {
        std::lock_guard<std::mutex> lk(api_mu_);
        wait_active_done();
        for (int i = 0; i < prep.n_pending; ++i) {
            const int idx = prep.pending[i].pre_idx;
            out_pending_ptrs[i] = (idx >= 0 && idx < pre_n_items_ && pre_ptrs_[idx] != nullptr)
                                      ? pre_ptrs_[idx]
                                      : (idx >= 0 && idx < pre_n_items_ ? pre_items_[idx].fallback_blob : nullptr);
        }
        pre_state_.store(kPreIdle, std::memory_order_release);
        pre_layer_.store(-1, std::memory_order_release);
    }

    // With equal slab sizes, keep the current hits alive in the idle bank during the next prediction.
    bool detach_hits() {
        std::lock_guard<std::mutex> lk(api_mu_);
        if (pre_cap_ != kWaveSlots || pre_state_.load(std::memory_order_acquire) != kPreIdle) return false;
        std::swap(pre_bank_, bank_[1]);
        return true;
    }

    /// Cancels any active prefetch and waits until all I/O workers are idle (called at verify-window end and dtor).
    void cancel_prefetch() {
        std::lock_guard<std::mutex> lk(api_mu_);
        cancel_prefetch_locked();
    }

    /// Starts a coalesced O_DIRECT wave read of up to `kWaveSlots` experts into `bank_[bank_idx & 1]`.
    void start_wave(int bank_idx, const SsdExpertReq* reqs, int n, bool predict_next = true) {
        const int b = bank_idx & 1;
        std::lock_guard<std::mutex> lk(api_mu_);
        wait_active_done();
        const int take = std::min(n, kWaveSlots);
        wave_n_items_[b] = take;
        if (take <= 0 || bank_[b] == nullptr) {
            wave_n_spans_[b] = 0;
            return;
        }
        for (int i = 0; i < take; ++i) wave_items_[b][i] = reqs[i];
        wave_n_spans_[b] = coalesce_ssd_extents(wave_items_[b], take, (size_t) take * max_blob_bytes_,
                                                wave_spans_[b], kWaveSlots);
        for (int i = 0; i < take; ++i) wave_ptrs_[b][i] = nullptr;
        wave_bank_idx_ = b;
        wave_busy_.store(true, std::memory_order_release);
        if (!predict_next || !launch_predict_locked(true)) launch_task_locked(TaskKind::Wave, 1);
    }

    /// Waits for `bank_[bank_idx & 1]`'s O_DIRECT wave read to complete and returns resolved pointer for each expert.
    int wait_wave(int bank_idx, SsdExpertReq* out_items, const uint8_t** out_ptrs) {
        const int b = bank_idx & 1;
        std::lock_guard<std::mutex> lk(api_mu_);
        wave_busy_.wait(true, std::memory_order_acquire);
        const int n = wave_n_items_[b];
        for (int i = 0; i < n; ++i) {
            out_items[i] = wave_items_[b][i];
            out_ptrs[i] = wave_ptrs_[b][i] != nullptr ? wave_ptrs_[b][i] : wave_items_[b][i].fallback_blob;
        }
        return n;
    }

    uint64_t direct_reads() const { return direct_reads_.load(std::memory_order_relaxed); }
    uint64_t buffered_fallbacks() const { return buffered_fallbacks_.load(std::memory_order_relaxed); }
    uint64_t coalesced_spans() const { return coalesced_spans_.load(std::memory_order_relaxed); }
    uint64_t prefetch_spans_read() const { return prefetch_spans_read_.load(std::memory_order_relaxed); }

private:
    enum class TaskKind : int { None = 0, Wave = 1, PrefetchSpans = 2, PrefetchPredict = 3, WavePredict = 4 };
    static constexpr int kPreIdle = 0;
    static constexpr int kPreScoring = 1;
    static constexpr int kPrePublished = 2;
    static constexpr int kPreCancelled = 3;

    int active_io_threads() const {
        return std::max(1, std::min((int) workers_.size(), io_cfg_.max_io_threads));
    }

    bool configure_locked(size_t max_blob_bytes, const basalt::prefill::DecodeIoBudgetConfig& cfg) {
        if (max_blob_bytes == 0 || max_blob_bytes > UINT32_MAX - 2 * kStageAlign) return false;
        if (configured() && max_blob_bytes <= max_blob_bytes_ && io_cfg_ == cfg) return true;
        cancel_prefetch_locked();
        const size_t stride = basalt::core::staged_buffer_bytes(max_blob_bytes);
        const int want_pre = std::clamp(cfg.max_prefetch, 0, kMaxPrefetchSlots);
        const bool need_alloc = bank_[0] == nullptr || stride > slot_stride_ || want_pre > pre_cap_;
        if (need_alloc) {
            free_banks();
            slot_stride_ = stride;
            max_blob_bytes_ = max_blob_bytes;
            pre_cap_ = want_pre;
            for (int b = 0; b < 2; ++b) {
                bank_[b] = (uint8_t*) platform::DirectFile::alloc_aligned((size_t) kWaveSlots * slot_stride_);
                if (bank_[b] == nullptr) { free_banks(); return false; }
            }
            if (pre_cap_ > 0) {
                pre_bank_ = (uint8_t*) platform::DirectFile::alloc_aligned((size_t) pre_cap_ * slot_stride_);
                if (pre_bank_ == nullptr) { free_banks(); return false; }
            }
        } else {
            max_blob_bytes_ = std::max(max_blob_bytes_, max_blob_bytes);
        }
        io_cfg_ = cfg;
        pacer_.configure(cfg.to_io_budget());
        const int want_threads = std::clamp(cfg.max_io_threads, 1, kMaxWorkers);
        while ((int) workers_.size() < want_threads) {
            const int wid = (int) workers_.size();
            workers_.emplace_back([this, wid] { worker_loop(wid); });
        }
        return true;
    }

    void free_banks() {
        for (int b = 0; b < 2; ++b) {
            if (bank_[b] != nullptr) { platform::DirectFile::free_aligned(bank_[b]); bank_[b] = nullptr; }
        }
        if (pre_bank_ != nullptr) { platform::DirectFile::free_aligned(pre_bank_); pre_bank_ = nullptr; }
        slot_stride_ = 0;
        pre_cap_ = 0;
    }

    void launch_task_locked(TaskKind kind, int n_workers) {
        if (n_workers <= 0) return;
        {
            std::lock_guard<std::mutex> wlk(work_mu_);
            task_kind_ = kind;
            task_workers_ = n_workers;
            active_workers_.store(n_workers, std::memory_order_release);
            ++work_gen_;
        }
        work_cv_.notify_all();
    }

    void wait_active_done() {
        if (active_workers_.load(std::memory_order_acquire) == 0) return;
        std::unique_lock<std::mutex> dlk(done_mu_);
        done_cv_.wait(dlk, [&] { return active_workers_.load(std::memory_order_acquire) == 0; });
    }

    void cancel_prefetch_locked() {
        pre_cancel_.store(true, std::memory_order_release);
        int st = pre_state_.load(std::memory_order_acquire);
        if (st == kPreScoring)
            (void) pre_state_.compare_exchange_strong(st, kPreCancelled, std::memory_order_acq_rel,
                                                      std::memory_order_acquire);
        wait_active_done();
        pre_state_.store(kPreIdle, std::memory_order_release);
        pre_layer_.store(-1, std::memory_order_release);
    }

    void shutdown() {
        cancel_prefetch();
        {
            std::lock_guard<std::mutex> wlk(work_mu_);
            quit_ = true;
        }
        work_cv_.notify_all();
        for (auto& t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
        free_banks();
    }

    void read_spans(const CoalescedSpan* spans, int ns, const SsdExpertReq* items,
                    uint8_t* bank, const uint8_t** ptrs, bool predicting) {
        static_assert(kMaxPrefetchSlots <= DecodeReadQueue::kDepth && kWaveSlots <= DecodeReadQueue::kDepth);
        DecodeReadQueue::Read reads[DecodeReadQueue::kDepth]{};
        for (int first = 0; first < ns;) {
            const int fd = spans[first].fd;
            int n = 0;
            while (first + n < ns && n < DecodeReadQueue::kDepth && spans[first + n].fd == fd) {
                const auto& sp = spans[first + n];
                const size_t offset = (size_t) sp.first_item * slot_stride_;
                const size_t cap = (size_t) sp.count * slot_stride_;
                if (sp.total_bytes <= cap - kStageAlign) reads[n] = {bank + offset, sp.off, sp.total_bytes};
                else reads[n] = {};
                ++n;
            }
            auto wanted = [&](int i) {
                return !predicting || (!pre_cancel_.load(std::memory_order_acquire) &&
                    (pre_keep_mask_.load(std::memory_order_acquire) & (1u << (first + i))));
            };
            auto publish = [&](int i, const uint8_t* base, bool direct) {
                const int s = first + i;
                const auto& sp = spans[s];
                (direct ? direct_reads_ : buffered_fallbacks_).fetch_add(1, std::memory_order_relaxed);
                if (sp.count > 1) coalesced_spans_.fetch_add(1, std::memory_order_relaxed);
                for (int k = 0; k < sp.count; ++k) {
                    const int idx = sp.first_item + k;
                    ptrs[idx] = base + (items[idx].off - sp.off);
                }
                if (predicting) {
                    pre_span_done_[s].store(1, std::memory_order_release);
                    prefetch_spans_read_.fetch_add(1, std::memory_order_relaxed);
                }
            };
            reader_.run(fd, reads, n, io_cfg_, pacer_, wanted, publish);
            first += n;
        }
    }

    void run_prefetch_spans() {
        read_spans(pre_spans_, pre_n_spans_, pre_items_, pre_bank_, pre_ptrs_, true);
    }

    void run_prefetch_predict(int wid) {
        const int W = score_workers_;
        const int e0 = pred_job_.n_expert * wid / W;
        const int e1 = pred_job_.n_expert * (wid + 1) / W;
        pred_job_.score_slice(pred_job_.score_ctx, pred_job_.layer, pred_job_.n_tok, pred_job_.xq,
                              e0, e1, pre_logits_.data(), pre_cancel_);
        if (score_arrive_.fetch_add(1, std::memory_order_acq_rel) + 1 == W) {
            if (!pre_cancel_.load(std::memory_order_acquire)) {
                int cand[kWarmExperts];
                const int nc = select_warm_candidates(pre_logits_.data(), pred_job_.n_tok, pred_job_.n_expert,
                                                      pred_job_.k, pred_job_.res0, pred_job_.res1, cand, kWarmExperts);
                const int limit = std::min(io_cfg_.max_prefetch, pre_cap_);
                int m = 0;
                for (int i = 0; i < nc && m < limit; ++i) {
                    SsdExpertReq r;
                    if (!was_hot(pred_job_.layer, cand[i]) &&
                        pred_job_.resolve_extent(pred_job_.resolve_ctx, pred_job_.layer, cand[i], r) &&
                        r.fd >= 0 && r.bytes > 0)
                        pre_items_[m++] = r;
                }
                pre_n_items_ = m;
                if (m > 0) {
                    pre_n_spans_ = coalesce_ssd_extents(pre_items_, m, (size_t) m * max_blob_bytes_,
                                                        pre_spans_, kMaxPrefetchSlots);
                    for (int i = 0; i < m; ++i) pre_ptrs_[i] = nullptr;
                    for (int s = 0; s < pre_n_spans_; ++s) pre_span_done_[s].store(0, std::memory_order_relaxed);
                    int expected = kPreScoring;
                    (void) pre_state_.compare_exchange_strong(expected, kPrePublished,
                                                              std::memory_order_acq_rel, std::memory_order_acquire);
                } else {
                    int expected = kPreScoring;
                    (void) pre_state_.compare_exchange_strong(expected, kPreCancelled,
                                                              std::memory_order_acq_rel, std::memory_order_acquire);
                }
            } else {
                int expected = kPreScoring;
                (void) pre_state_.compare_exchange_strong(expected, kPreCancelled,
                                                          std::memory_order_acq_rel, std::memory_order_acquire);
            }
            if (pre_state_.load(std::memory_order_acquire) == kPrePublished) {
                // Demand owns the queue until its last completion. Scoring never holds up a wave.
                wave_busy_.wait(true, std::memory_order_acquire);
                run_prefetch_spans();
            }
        }
    }

    void worker_loop(int wid) {
        uint64_t seen = 0;
        for (;;) {
            TaskKind kind = TaskKind::None;
            int n_workers = 0;
            {
                std::unique_lock<std::mutex> wlk(work_mu_);
                work_cv_.wait(wlk, [&] { return quit_ || work_gen_ != seen; });
                if (quit_) return;
                seen = work_gen_;
                kind = task_kind_;
                n_workers = task_workers_;
            }
            if (wid >= n_workers) continue;
            if (kind == TaskKind::Wave || (kind == TaskKind::WavePredict && wid == 0)) {
                const int b = wave_bank_idx_;
                read_spans(wave_spans_[b], wave_n_spans_[b], wave_items_[b], bank_[b], wave_ptrs_[b], false);
                wave_busy_.store(false, std::memory_order_release);
                wave_busy_.notify_all();
                if (kind == TaskKind::WavePredict && n_workers == 1) run_prefetch_predict(0);
            } else if (kind == TaskKind::WavePredict) {
                run_prefetch_predict(wid - 1);
            } else if (kind == TaskKind::PrefetchSpans) {
                run_prefetch_spans();
            } else if (kind == TaskKind::PrefetchPredict) {
                run_prefetch_predict(wid);
            }
            if (active_workers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(done_mu_);
                done_cv_.notify_all();
            }
        }
    }

    std::mutex api_mu_;
    basalt::prefill::DecodeIoBudgetConfig io_cfg_{};
    basalt::prefill::IoBudgetPacer pacer_{};
    DecodeReadQueue reader_;

    uint8_t* bank_[2] = {nullptr, nullptr};
    uint8_t* pre_bank_ = nullptr;
    size_t slot_stride_ = 0;
    size_t max_blob_bytes_ = 0;
    int pre_cap_ = 0;

    // Double-buffered wave state
    std::atomic<bool> wave_busy_{false};
    int wave_bank_idx_ = 0;
    SsdExpertReq wave_items_[2][kWaveSlots]{};
    int wave_n_items_[2] = {0, 0};
    CoalescedSpan wave_spans_[2][kWaveSlots]{};
    int wave_n_spans_[2] = {0, 0};
    const uint8_t* wave_ptrs_[2][kWaveSlots]{};

    // Speculative next-layer prefetch state
    NextLayerPredict armed_{};
    NextLayerPredict pred_job_{};
    std::vector<float> pre_logits_;
    std::vector<std::vector<int32_t>> hot_;
    SsdExpertReq pre_items_[kMaxPrefetchSlots]{};
    int pre_n_items_ = 0;
    CoalescedSpan pre_spans_[kMaxPrefetchSlots]{};
    int pre_n_spans_ = 0;
    const uint8_t* pre_ptrs_[kMaxPrefetchSlots]{};
    std::atomic<int> pre_span_done_[kMaxPrefetchSlots]{};
    std::atomic<int> pre_layer_{-1};
    std::atomic<int> pre_state_{kPreIdle};
    std::atomic<bool> pre_cancel_{false};
    std::atomic<uint32_t> pre_keep_mask_{~uint32_t{0}};
    std::atomic<int> score_arrive_{0};
    int score_workers_ = 1;

    // Worker pool
    std::mutex work_mu_;
    std::condition_variable work_cv_;
    uint64_t work_gen_ = 0;
    TaskKind task_kind_ = TaskKind::None;
    int task_workers_ = 0;
    bool quit_ = false;
    std::atomic<int> active_workers_{0};
    std::mutex done_mu_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;

    // Telemetry
    std::atomic<uint64_t> direct_reads_{0};
    std::atomic<uint64_t> buffered_fallbacks_{0};
    std::atomic<uint64_t> coalesced_spans_{0};
    std::atomic<uint64_t> prefetch_spans_read_{0};
};

}  // namespace basalt::core

// src/models/qwen4exp/prefill/staging.cpp - the prompt's expert stager: unified StageRing + O_DIRECT + prefetch lane.
#include "staging.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/staged_read.hpp"

namespace basalt::prefill {

bool Stager::init(size_t blob_bytes, int nthreads) {
    cudaGetDevice(&device);
    buf.assign((size_t) kBufMax, nullptr);
    pinned.assign((size_t) kBufMax, 0);
    dma_done.assign((size_t) kBufMax, nullptr);
    pageable.resize((size_t) kBufMax);
    for (int i = 0; i < kPrefetchSlots; ++i) pre_ready[i].store(0, std::memory_order_relaxed);
    for (int i = 0; i < kRing; ++i) { span_start_[i] = -1; span_end_[i] = -1; span_done_[i] = 0; }
    buffer_bytes = blob_bytes + 3 * core::kStageAlign;   // align the pointer, then round both file edges
    slot_stride_ = core::round_up_align(buffer_bytes);
    init_threads_ = std::max(1, nthreads);
    return true;
}

// Fully resident and already pinned tiers never need a second host copy. Grow lazily per used slot range, preferring
// one contiguous 4 KiB-aligned pinned slab per lane so io_uring fixed buffers and contiguous-LBA coalescing run with
// zero extra host RAM.
void Stager::ensure_range(size_t first, size_t end) {
    std::lock_guard<std::mutex> alk(alloc_mu_);
    const core::OnDevice od(device);
    const size_t hi = std::min(end, (size_t) kBufMax);
    if (first == 0 && hi <= (size_t) kRing && main_slab_ == nullptr && slot_stride_ > 0) {
        const size_t slab_slots = std::min((size_t) kRing, std::max(hi, (size_t) active_ring));
        bool any_allocated = false;
        for (size_t i = 0; i < slab_slots; ++i)
            if (buf[i] != nullptr) { any_allocated = true; break; }
        if (!any_allocated && slab_slots > 0) {
            const size_t bytes = slab_slots * slot_stride_;
            if (cudaHostAlloc((void**) &main_slab_, bytes, cudaHostAllocDefault) == cudaSuccess) {
                main_slab_bytes_ = bytes;
                main_slab_slots_ = (int) slab_slots;
                for (size_t i = 0; i < slab_slots; ++i) {
                    buf[i] = main_slab_ + i * slot_stride_;
                    pinned[i] = 0;   // owned by main_slab_, freed once in ~Stager()
                }
            } else {
                cudaGetLastError();
                main_slab_ = nullptr;
            }
        }
    } else if (first == (size_t) kRing && hi <= (size_t) kBufMax && pre_slab_ == nullptr && slot_stride_ > 0) {
        bool any_allocated = false;
        for (size_t i = (size_t) kRing; i < (size_t) kBufMax; ++i)
            if (buf[i] != nullptr) { any_allocated = true; break; }
        if (!any_allocated) {
            const size_t bytes = (size_t) kPrefetchSlots * slot_stride_;
            if (cudaHostAlloc((void**) &pre_slab_, bytes, cudaHostAllocDefault) == cudaSuccess) {
                pre_slab_bytes_ = bytes;
                for (size_t i = 0; i < (size_t) kPrefetchSlots; ++i) {
                    buf[(size_t) kRing + i] = pre_slab_ + i * slot_stride_;
                    pinned[(size_t) kRing + i] = 0;   // owned by pre_slab_, freed once in ~Stager()
                }
            } else {
                cudaGetLastError();
                pre_slab_ = nullptr;
            }
        }
    }
    for (size_t i = first; i < hi; ++i) {
        if (!buf[i]) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], buffer_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[i].resize(buffer_bytes);
                buf[i] = pageable[i].data();
            }
        }
        if (dma_done[i] == nullptr && cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            dma_done[i] = nullptr;
        }
    }
}

void Stager::open_directs(const std::vector<Job>& js) {
    std::vector<int> checked;   // each model file once per layer: its jobs share the descriptor
    std::lock_guard<std::mutex> dlk(direct_mu_);
    for (const Job& jb : js) {
        if (jb.fd < 0 || std::find(checked.begin(), checked.end(), jb.fd) != checked.end()) continue;
        checked.push_back(jb.fd);
        (void) directs.ensure(jb.fd);
    }
}

Stager::~Stager() {
    finish();
    finish_prefetch();
    { std::lock_guard<std::mutex> lk(mu); quit = true; }
    cv.notify_all();
    for (auto& t : threads) t.join();
    { std::lock_guard<std::mutex> plk(pre_mu); pre_quit = true; }
    pre_cv.notify_all();
    for (auto& t : pre_threads) t.join();
    direct_reader_.clear();
    pre_direct_reader_.clear();
    {
        std::lock_guard<std::mutex> dlk(direct_mu_);
        directs.clear();
    }
    const core::OnDevice od(device);
    for (size_t i = 0; i < dma_done.size(); ++i)
        if (dma_done[i]) cudaEventDestroy(dma_done[i]);
    if (main_slab_) cudaFreeHost(main_slab_);
    if (pre_slab_) cudaFreeHost(pre_slab_);
    for (size_t i = 0; i < buf.size(); ++i)
        if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
}

const uint8_t* Stager::read_job(const Job& jb, uint8_t* dst, int j, bool allow_ahead) {
    if (jb.fd >= 0) {
        pacer_.pace(jb.bytes);
        const size_t pad = (-(uintptr_t) dst) & (core::kStageAlign - 1);
        int direct = -1;
        {
            std::lock_guard<std::mutex> dlk(direct_mu_);
            direct = directs.find(jb.fd);
        }
        const auto* data = core::read_staged(direct, jb.fd, dst + pad, jb.off, jb.bytes);
        if (data) return data;
        if (jb.src != nullptr) std::memcpy(dst, jb.src, jb.bytes);   // the mapping as the last fallback
        return dst;
    }
    if (allow_ahead && !skip_willneed_for_ram_reserve(basalt::platform::ram_reserve())) {
        const size_t a = (size_t) j + kAhead;
        if (a < jobs.size() && jobs[a].fd < 0) basalt::platform::advise_willneed(jobs[a].src, jobs[a].bytes);
    }
    std::memcpy(dst, jb.src, jb.bytes);
    return dst;
}

void Stager::work(int tid) {
    cudaSetDevice(device);
    uint32_t seen = 0;
    for (;;) {
        int ring_depth = kMemRing;
        bool use_direct = false;
        int inflight = kIoThreads;
        size_t burst_cap = SIZE_MAX;
        size_t inflight_bytes_cap = PrefillDirectReader::kDefaultMaxInflightBytes;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = gen;
            ring_depth = active_ring;
            use_direct = main_use_direct_;
            inflight = direct_inflight_;
            burst_cap = direct_burst_bytes_;
            inflight_bytes_cap = direct_inflight_bytes_;
        }
        // File-backed SSD streaming: worker 0 drives an async DirectFile (io_uring fixed-file + multi-shard)
        // sliding window without mutex contention or thread-per-read blocking; other workers stay parked.
        // (`active` was already incremented by `start()` under `mu` so `finish()` can never race ahead of wake.)
        if (use_direct) {
            if (tid != 0) continue;
            if (!main_abort.load(std::memory_order_acquire)) {
                const int n_jobs = (int) jobs.size();
                PrefillDirectReader::CoalescePolicy coalesce{};
                if (main_slab_ != nullptr && main_slab_slots_ >= ring_depth && slot_stride_ > 0) {
                    coalesce.slot_stride = slot_stride_;
                    coalesce.ring_depth = ring_depth;
                }
                (void) direct_reader_.run_coalesced(
                    jobs.data(), n_jobs, inflight, pacer_, main_abort,
                    [&](int j, bool block) -> uint8_t* {
                        const int b = j % ring_depth;
                        if (block) {
                            if (!ring.acquire(j)) return nullptr;
                            if (dma_done[(size_t) b] != nullptr) cudaEventSynchronize(dma_done[(size_t) b]);
                            return buf[(size_t) b];
                        }
                        if (!ring.try_acquire(j)) return nullptr;
                        if (dma_done[(size_t) b] != nullptr && cudaEventQuery(dma_done[(size_t) b]) != cudaSuccess)
                            return nullptr;
                        return buf[(size_t) b];
                    },
                    [&](int j, const uint8_t* data) {
                        const int b = j % ring_depth;
                        staged[(size_t) b] = data;
                        ring.publish(j);
                        core::progress_beat();
                    },
                    [&](int j, uint8_t* dst) -> const uint8_t* {
                        return read_job(jobs[(size_t) j], dst, j, /*allow_ahead=*/true);
                    },
                    burst_cap, coalesce,
                    [&](int job0, int count) {
                        const int end_j = job0 + count - 1;
                        for (int m = 0; m < count; ++m) {
                            const int b = (job0 + m) % ring_depth;
                            span_start_[(size_t) b] = job0;
                            span_end_[(size_t) b] = end_j;
                            span_done_[(size_t) b] = 0;
                        }
                    },
                    inflight_bytes_cap, &shared_prefill_inflight_budget());
            }
            if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) active.notify_all();
            continue;
        }
        // RAM memcpy path: drain main-ring jobs across `threads`.
        for (;;) {
            active.fetch_add(1, std::memory_order_acq_rel);
            const int j = claim(seen);
            if (j < 0) {
                if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) active.notify_all();
                break;
            }
            const int b = j % ring_depth;
            if (!ring.acquire(j)) {
                if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) active.notify_all();
                break;
            }
            if (dma_done[(size_t) b] != nullptr) cudaEventSynchronize(dma_done[(size_t) b]);
            staged[(size_t) b] = read_job(jobs[(size_t) j], buf[(size_t) b], j, /*allow_ahead=*/true);
            ring.publish(j);
            core::progress_beat();   // an expert's blob is on its way: the drive is behind us, not stopped
            if (active.fetch_sub(1, std::memory_order_acq_rel) == 1) active.notify_all();
        }
    }
}

void Stager::work_prefetch(int tid) {
    cudaSetDevice(device);
    uint32_t pre_seen = 0;
    for (;;) {
        bool use_direct = false;
        int inflight = 8;
        size_t burst_cap = SIZE_MAX;
        size_t inflight_bytes_cap = PrefillDirectReader::kDefaultMaxInflightBytes;
        {
            std::unique_lock<std::mutex> lk(pre_mu);
            pre_cv.wait(lk, [&] { return pre_quit || pre_gen != pre_seen; });
            if (pre_quit) return;
            pre_seen = pre_gen;
            use_direct = pre_use_direct_;
            inflight = pre_direct_inflight_;
            burst_cap = pre_direct_burst_bytes_;
            inflight_bytes_cap = pre_direct_inflight_bytes_;
        }
        if (use_direct) {
            if (tid != 0) continue;
            if (!pre_abort.load(std::memory_order_acquire)) {
                const int n_pre = (int) pre_jobs.size();
                (void) pre_direct_reader_.run(
                    pre_jobs.data(), n_pre, inflight, pacer_, pre_abort,
                    [&](int p, bool block) -> uint8_t* {
                        if (pre_abort.load(std::memory_order_acquire)) return nullptr;
                        const int b = kRing + p;
                        if (dma_done[(size_t) b] != nullptr) {
                            if (block) cudaEventSynchronize(dma_done[(size_t) b]);
                            else if (cudaEventQuery(dma_done[(size_t) b]) != cudaSuccess) return nullptr;
                        }
                        return buf[(size_t) b];
                    },
                    [&](int p, const uint8_t* data) {
                        const int b = kRing + p;
                        staged[(size_t) b] = data;
                        pre_ready[(size_t) p].store(1, std::memory_order_release);
                        pre_ready[(size_t) p].notify_all();
                        core::progress_beat();
                    },
                    [&](int p, uint8_t* dst) -> const uint8_t* {
                        return read_job(pre_jobs[(size_t) p], dst, p, /*allow_ahead=*/false);
                    },
                    burst_cap, inflight_bytes_cap, &shared_prefill_inflight_budget());
            }
            if (pre_active.fetch_sub(1, std::memory_order_acq_rel) == 1) pre_active.notify_all();
            continue;
        }
        // Drain asynchronous RAM lookahead prefetch jobs into dedicated slots [kRing, kBufMax) without touching `ring`.
        for (;;) {
            pre_active.fetch_add(1, std::memory_order_acq_rel);
            const int p = claim_prefetch(pre_seen);
            if (p < 0) {
                if (pre_active.fetch_sub(1, std::memory_order_acq_rel) == 1) pre_active.notify_all();
                break;
            }
            if (pre_abort.load(std::memory_order_acquire)) {
                if (pre_active.fetch_sub(1, std::memory_order_acq_rel) == 1) pre_active.notify_all();
                break;
            }
            const int b = kRing + p;
            if (dma_done[(size_t) b] != nullptr) cudaEventSynchronize(dma_done[(size_t) b]);
            staged[(size_t) b] = read_job(pre_jobs[(size_t) p], buf[(size_t) b], p, /*allow_ahead=*/false);
            pre_ready[(size_t) p].store(1, std::memory_order_release);
            pre_ready[(size_t) p].notify_all();
            core::progress_beat();
            if (pre_active.fetch_sub(1, std::memory_order_acq_rel) == 1) pre_active.notify_all();
        }
    }
}

int Stager::claim(uint32_t g) {
    uint64_t cur = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (cur >> 32) != g) return -1;
        const int n = (int) ((cur >> 16) & 0xffff), i = (int) (cur & 0xffff);
        if (i >= n) return -1;
        if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) return i;
    }
}

int Stager::claim_prefetch(uint32_t g) {
    uint64_t cur = pre_head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (cur >> 32) != g) return -1;
        const int n = (int) ((cur >> 16) & 0xffff), i = (int) (cur & 0xffff);
        if (i >= n) return -1;
        if (pre_head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel)) return i;
    }
}

void Stager::start(std::vector<Job>&& js) {
    if (js.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    jobs = std::move(js);
    bool any_file = false;
    const bool skip_advise = skip_willneed_for_ram_reserve(basalt::platform::ram_reserve());
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (jobs[i].fd >= 0) any_file = true;
        else if (!skip_advise && i < kAhead) platform::advise_willneed(jobs[i].src, jobs[i].bytes);
    }
    active_ring = stager_ring_depth(any_file, kFileRing, kMemRing);
    ensure_range(0, StageRing::buffers(jobs.size(), active_ring));
    for (int i = 0; i < kRing; ++i) { span_start_[i] = -1; span_end_[i] = -1; span_done_[i] = 0; }
    if (any_file && main_slab_ != nullptr) direct_reader_.register_buffer(main_slab_, main_slab_bytes_);
    ring.reset(active_ring);
    if (any_file) open_directs(jobs);
    const IoBudgetConfig io_cfg = resolve_io_budget(
        basalt::platform::ram_reserve(), any_file,
        core::exp_flag("ssd_io_mbps", -1.0), core::exp_flag("ssd_io_burst_mib", -1.0),
        (int) core::exp_flag("ssd_io_threads", -1.0), kIoThreads, kFileRing / 2);
    if (any_file) pacer_.configure(io_cfg);
    main_use_direct_ = any_file;
    direct_inflight_ = std::clamp(io_cfg.max_io_threads, 1, std::min(active_ring, PrefillDirectReader::kMaxInflight));
    direct_burst_bytes_ = io_cfg.active() ? io_cfg.burst_bytes : SIZE_MAX;
    direct_inflight_bytes_ = prefill_max_inflight_bytes();
    main_abort.store(false, std::memory_order_relaxed);
    // Async DirectFile drives full NVMe queue depth from worker 0; RAM memcpy scales with `init_threads_`.
    const size_t want_threads = any_file ? size_t{1} : std::min(jobs.size(), (size_t) init_threads_);
    while (threads.size() < want_threads) {
        const int wid = (int) threads.size();
        threads.emplace_back([this, wid] { work(wid); });
    }
    if (any_file) active.fetch_add(1, std::memory_order_acq_rel);
    ++gen;
    head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
    cv.notify_all();
}

const uint8_t* Stager::wait(int j) {
    return ring.ready(j) ? staged[(size_t) (j % active_ring)] : nullptr;
}

cudaError_t Stager::issued_one(int j, cudaStream_t copy) {
    const size_t b = (size_t) (j % active_ring);
    const cudaError_t self_err =
        dma_done[b] != nullptr ? cudaEventRecord(dma_done[b], copy) : cudaStreamSynchronize(copy);
    if (self_err != cudaSuccess) return self_err;
    const int s0 = span_start_[b] >= 0 ? span_start_[b] : j;
    const int se = span_end_[b] >= 0 ? span_end_[b] : j;
    if (s0 == j && se == j) {
        span_start_[b] = -1;
        span_end_[b] = -1;
        span_done_[b] = 0;
        ring.issued(j);
        return cudaSuccess;
    }
    span_done_[b] = 1;
    for (int s = s0; s <= se; ++s) {
        if (span_done_[(size_t) (s % active_ring)] == 0) return cudaSuccess;
    }
    for (int s = s0; s <= se; ++s) {
        const size_t sb = (size_t) (s % active_ring);
        span_start_[sb] = -1;
        span_end_[sb] = -1;
        span_done_[sb] = 0;
        ring.issued(s);
    }
    return cudaSuccess;
}

void Stager::finish() {
    head.exchange((uint64_t) gen << 32, std::memory_order_acq_rel);   // acquire every successful claim
    main_abort.store(true, std::memory_order_release);
    shared_prefill_inflight_budget().notify_all();
    ring.cancel();
    for (;;) {
        const int a = active.load(std::memory_order_acquire);
        if (a == 0) break;
        active.wait(a, std::memory_order_acquire);
    }
}

void Stager::start_prefetch(std::vector<Job>&& js) {
    finish_prefetch();
    if (js.empty()) return;
    if (js.size() > (size_t) kPrefetchSlots) js.resize((size_t) kPrefetchSlots);
    std::lock_guard<std::mutex> lk(pre_mu);
    pre_jobs = std::move(js);
    bool any_file = false;
    for (size_t i = 0; i < pre_jobs.size(); ++i) {
        pre_ready[i].store(0, std::memory_order_relaxed);
        if (pre_jobs[i].fd >= 0) any_file = true;
    }
    ensure_range((size_t) kRing, (size_t) kRing + pre_jobs.size());
    if (any_file && pre_slab_ != nullptr) pre_direct_reader_.register_buffer(pre_slab_, pre_slab_bytes_);
    if (any_file) open_directs(pre_jobs);
    const IoBudgetConfig io_cfg = resolve_io_budget(
        basalt::platform::ram_reserve(), any_file,
        core::exp_flag("ssd_io_mbps", -1.0), core::exp_flag("ssd_io_burst_mib", -1.0),
        (int) core::exp_flag("ssd_io_threads", -1.0), kIoThreads, kFileRing / 2);
    if (any_file) pacer_.configure(io_cfg);
    pre_use_direct_ = any_file;
    pre_direct_inflight_ = std::clamp(
        (int) prefetch_threads(pre_jobs.size(), any_file, std::min(io_cfg.max_io_threads, 8), init_threads_),
        1, PrefillDirectReader::kMaxInflight);
    pre_direct_burst_bytes_ = io_cfg.active() ? io_cfg.burst_bytes : SIZE_MAX;
    pre_direct_inflight_bytes_ = prefill_max_inflight_bytes();
    const size_t want_pre = any_file
        ? size_t{1}
        : prefetch_threads(pre_jobs.size(), false, io_cfg.max_io_threads, init_threads_);
    while (pre_threads.size() < want_pre) {
        const int wid = (int) pre_threads.size();
        pre_threads.emplace_back([this, wid] { work_prefetch(wid); });
    }
    pre_abort.store(false, std::memory_order_relaxed);
    if (any_file) pre_active.fetch_add(1, std::memory_order_acq_rel);
    ++pre_gen;
    pre_head.store((uint64_t) pre_gen << 32 | (uint64_t) pre_jobs.size() << 16, std::memory_order_release);
    pre_cv.notify_all();
}

const uint8_t* Stager::wait_prefetch(int slot) {
    while (pre_ready[(size_t) slot].load(std::memory_order_acquire) == 0)
        pre_ready[(size_t) slot].wait(0, std::memory_order_acquire);
    return staged[(size_t) (kRing + slot)];
}

cudaError_t Stager::issued_prefetch(int slot, cudaStream_t copy) {
    const size_t b = (size_t) (kRing + slot);
    return dma_done[b] != nullptr ? cudaEventRecord(dma_done[b], copy) : cudaStreamSynchronize(copy);
}

void Stager::finish_prefetch() {
    pre_head.exchange((uint64_t) pre_gen << 32, std::memory_order_acq_rel);
    pre_abort.store(true, std::memory_order_release);
    shared_prefill_inflight_budget().notify_all();
    for (;;) {
        const int a = pre_active.load(std::memory_order_acquire);
        if (a == 0) break;
        pre_active.wait(a, std::memory_order_acquire);
    }
}

Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j{b, bytes};
    if (!src.pinned(l, e)) {
        int fd = -1;
        uint64_t off = 0;
        if (src.file_extent(l, e, fd, off)) { j.fd = fd; j.off = off; }
    }
    return j;
}

}  // namespace basalt::prefill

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
    buffer_bytes = blob_bytes + 3 * core::kStageAlign;   // align the pointer, then round both file edges
    init_threads_ = std::max(1, nthreads);
    return true;
}

// Fully resident and already pinned tiers never need a second host copy. Grow lazily per used slot range.
void Stager::ensure_range(size_t first, size_t end) {
    std::lock_guard<std::mutex> alk(alloc_mu_);
    const core::OnDevice od(device);
    const size_t hi = std::min(end, (size_t) kBufMax);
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
    {
        std::lock_guard<std::mutex> dlk(direct_mu_);
        directs.clear();
    }
    const core::OnDevice od(device);
    for (size_t i = 0; i < dma_done.size(); ++i)
        if (dma_done[i]) cudaEventDestroy(dma_done[i]);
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

void Stager::work() {
    cudaSetDevice(device);
    uint32_t seen = 0;
    for (;;) {
        int ring_depth = kMemRing;
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = gen;
            ring_depth = active_ring;
        }
        // Drain main-ring jobs only; lookahead prefetch runs on dedicated `pre_threads` so ring backpressure can
        // never starve or AB-BA deadlock `wait_prefetch()`.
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

void Stager::work_prefetch() {
    cudaSetDevice(device);
    uint32_t pre_seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(pre_mu);
            pre_cv.wait(lk, [&] { return pre_quit || pre_gen != pre_seen; });
            if (pre_quit) return;
            pre_seen = pre_gen;
        }
        // Drain asynchronous lookahead prefetch jobs into dedicated slots [kRing, kBufMax) without touching `ring`.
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
    ring.reset(active_ring);
    if (any_file) open_directs(jobs);
    const IoBudgetConfig io_cfg = resolve_io_budget(
        basalt::platform::ram_reserve(), any_file,
        core::exp_flag("ssd_io_mbps", -1.0), core::exp_flag("ssd_io_burst_mib", -1.0),
        (int) core::exp_flag("ssd_io_threads", -1.0), kIoThreads, kFileRing / 2);
    if (any_file) pacer_.configure(io_cfg);
    const size_t want_threads = any_file ? std::min(jobs.size(), (size_t) io_cfg.max_io_threads)
                                         : std::min(jobs.size(), (size_t) init_threads_);
    while (threads.size() < want_threads) threads.emplace_back([this] { work(); });
    ++gen;
    head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
    cv.notify_all();
}

const uint8_t* Stager::wait(int j) {
    return ring.ready(j) ? staged[(size_t) (j % active_ring)] : nullptr;
}

cudaError_t Stager::issued_one(int j, cudaStream_t copy) {
    const size_t b = (size_t) (j % active_ring);
    const cudaError_t e = dma_done[b] != nullptr ? cudaEventRecord(dma_done[b], copy) : cudaStreamSynchronize(copy);
    if (e == cudaSuccess) ring.issued(j);
    return e;
}

void Stager::finish() {
    head.exchange((uint64_t) gen << 32, std::memory_order_acq_rel);   // acquire every successful claim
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
    if (any_file) open_directs(pre_jobs);
    const IoBudgetConfig io_cfg = resolve_io_budget(
        basalt::platform::ram_reserve(), any_file,
        core::exp_flag("ssd_io_mbps", -1.0), core::exp_flag("ssd_io_burst_mib", -1.0),
        (int) core::exp_flag("ssd_io_threads", -1.0), kIoThreads, kFileRing / 2);
    if (any_file) pacer_.configure(io_cfg);
    const size_t want_pre = any_file
        ? std::min(pre_jobs.size(), (size_t) std::max(1, std::min(io_cfg.max_io_threads, 2)))
        : std::min(pre_jobs.size(), (size_t) std::max(1, std::min(init_threads_, 2)));
    while (pre_threads.size() < want_pre) pre_threads.emplace_back([this] { work_prefetch(); });
    pre_abort.store(false, std::memory_order_relaxed);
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

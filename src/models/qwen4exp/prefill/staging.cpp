// src/models/qwen4exp/prefill/staging.cpp - the prompt's expert stager: its reader threads and its jobs (staging.hpp).
#include "staging.hpp"
#include "basalt/core/staged_read.hpp"

namespace basalt::prefill {

bool Stager::init(size_t blob_bytes, int nthreads) {
    cudaGetDevice(&device);
    buf.assign((size_t) kRing, nullptr);
    pinned.assign((size_t) kRing, 0);
    dma_done.assign((size_t) kRing, nullptr);
    pageable.resize(kRing);
    buffer_bytes = blob_bytes + 3 * core::kStageAlign;   // align the pointer, then round both file edges
    for (int i = 0; i < kRing; ++i)
        if (cudaEventCreateWithFlags(&dma_done[i], cudaEventDisableTiming) != cudaSuccess) return false;
    for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
    return true;
}

// Fully resident and already pinned tiers never need a second host copy. Grow once per used slot.
void Stager::ensure_buffers(size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (buf[i]) continue;
        pinned[i] = cudaHostAlloc((void**) &buf[i], buffer_bytes, cudaHostAllocDefault) == cudaSuccess;
        if (!pinned[i]) {
            cudaGetLastError();
            pageable[i].resize(buffer_bytes);
            buf[i] = pageable[i].data();
        }
    }
}

Stager::~Stager() {
    finish();
    { std::lock_guard<std::mutex> lk(mu); quit = true; }
    cv.notify_all();
    for (auto& t : threads) t.join();
    const core::OnDevice od(device);
    for (size_t i = 0; i < dma_done.size(); ++i)
        if (dma_done[i]) cudaEventDestroy(dma_done[i]);
    for (size_t i = 0; i < buf.size(); ++i)
        if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
}

void Stager::work() {
    cudaSetDevice(device);
    uint32_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return quit || gen != seen; });
            if (quit) return;
            seen = gen;
        }
        for (;;) {
            active.fetch_add(1, std::memory_order_acq_rel);
            const int j = claim(seen);
            if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
            const int b = j % kRing;
            if (!ring.acquire(j)) {
                active.fetch_sub(1, std::memory_order_acq_rel);
                break;
            }
            // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
            // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
            // was a ring entry the routing skipped (an event never recorded returns at once)
            cudaEventSynchronize(dma_done[b]);
            const Job& jb = jobs[(size_t) j];
            staged[b] = buf[b];
            if (jb.fd >= 0) {
                const size_t pad = (-(uintptr_t) buf[b]) & (core::kStageAlign - 1);
                const int direct = jb.fd == source_fd ? direct_fd : -1;
                const auto* data = core::read_staged(direct, jb.fd, buf[b] + pad, jb.off, jb.bytes);
                if (data) staged[b] = data;
                else std::memcpy(buf[b], jb.src, jb.bytes);   // the mapping as the last fallback
            } else {
                const size_t a = (size_t) j + kAhead;
                if (a < jobs.size() && jobs[a].fd < 0) basalt::platform::advise_willneed(jobs[a].src, jobs[a].bytes);
                std::memcpy(buf[b], jb.src, jb.bytes);
            }
            ring.publish(j);
            core::progress_beat();   // an expert's blob is on its way: the drive is behind us, not stopped
            active.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}

int Stager::claim(uint32_t g) {
    uint64_t cur = head.load(std::memory_order_acquire);
    for (;;) {
        if ((uint32_t) (cur >> 32) != g) return -1;
        const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
        if (j >= n) return -1;
        if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
    }
}

void Stager::start(std::vector<Job>&& js) {
    if (js.empty()) return;
    std::lock_guard<std::mutex> lk(mu);
    jobs = std::move(js);
    ensure_buffers(StageRing::buffers(jobs.size()));
    ring.reset();
    for (size_t i = 0; i < jobs.size(); ++i) {
        if (jobs[i].fd >= 0) {
            if (source_fd < 0) {
                source_fd = jobs[i].fd;
                direct_fd = platform::open_unbuffered(source_fd);
            }
        } else if (i < kAhead) platform::advise_willneed(jobs[i].src, jobs[i].bytes);
    }
    const size_t readers = std::min(jobs.size(), (size_t) kIoThreads);
    while (source_fd >= 0 && threads.size() < readers) threads.emplace_back([this] { work(); });
    ++gen;
    head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
    cv.notify_all();
}

const uint8_t* Stager::wait(int j) {
    return ring.ready(j) ? staged[j % kRing] : nullptr;
}

cudaError_t Stager::issued_one(int j, cudaStream_t copy) {
    const cudaError_t e = cudaEventRecord(dma_done[j % kRing], copy);
    if (e == cudaSuccess) ring.issued(j);
    return e;
}

void Stager::finish() {
    head.exchange((uint64_t) gen << 32, std::memory_order_acq_rel);   // acquire every successful claim
    ring.cancel();
    while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
    if (direct_fd >= 0) platform::close_fd(direct_fd);
    direct_fd = source_fd = -1;
}

Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j{b, bytes};
    int fd = -1;
    uint64_t off = 0;
    if (src.file_extent(l, e, fd, off)) { j.fd = fd; j.off = off; }
    return j;
}

}  // namespace basalt::prefill

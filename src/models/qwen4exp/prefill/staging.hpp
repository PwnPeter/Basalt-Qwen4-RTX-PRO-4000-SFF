#pragma once

#include "common.hpp"
#include "direct_fd_cache.hpp"
#include "io_budget_pacer.hpp"
#include "ssd_direct_reader.hpp"
#include "ssd_lookahead_policy.hpp"
#include "stage_ring.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <cerrno>

namespace basalt::prefill {
using namespace detail;

// The experts the arena could not pin are copied (or read via O_DIRECT) into aligned pinned buffers by these threads,
// ahead of the launches.  Copied in line by the launching thread they would leave the GPU without queued work while
// each memcpy/read runs.  Job j - a layer's j-th unpinned expert, in launch order - lands in host buffer
// j % active_ring, which is free again once the DMA of job j - active_ring (recorded by the launching thread) is done.
// In non-stream_all mode, dedicated slots [kRing, kRing + kPrefetchSlots) hold asynchronous next-layer lookahead
// prefetches overlapped with the next layer's attention without competing with the main ring.
struct Stager {
    // the pinned ring's active depth: 32 for unpinned RAM copies, 64 for O_DIRECT NVMe file-tier streaming
    static constexpr int kMemRing = StageRing::kMemDepth;
    static constexpr int kFileRing = StageRing::kFileDepth;
    static constexpr int kRing = StageRing::depth;
    static constexpr int kPrefetchSlots = 16;
    static constexpr int kBufMax = kRing + kPrefetchSlots;
    int active_ring = kMemRing;
    int init_threads_ = 2;
    // how many jobs ahead of the one being copied the OS is asked to read from the file (disabled under --ram-reserve-mib)
    static constexpr size_t kAhead = 64;
    // a job whose bytes are only in the model file (fd >= 0) is read into the buffer with aligned O_DIRECT pread at
    // `off` (falling back to buffered pread if unbuffered I/O fails); the others are copied from `src`
    struct Job { const uint8_t* src; size_t bytes; int fd = -1; uint64_t off = 0; };
    // reader threads for the file-backed jobs: each blocks in its read, so the threads are the reads in flight
    static constexpr int kIoThreads = 16;
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    StageRing ring;
    size_t buffer_bytes = 0;
    size_t slot_stride_ = 0;
    uint8_t* main_slab_ = nullptr;                // contiguous 4 KiB-aligned pinned slab for main ring (READ_FIXED + LBA coalesce)
    size_t main_slab_bytes_ = 0;
    int main_slab_slots_ = 0;
    uint8_t* pre_slab_ = nullptr;                 // contiguous 4 KiB-aligned pinned slab for prefetch lane (READ_FIXED)
    size_t pre_slab_bytes_ = 0;
    int span_start_[kRing]{};                     // coalesced span bounds per main ring slot (-1 when single-job)
    int span_end_[kRing]{};
    uint8_t span_done_[kRing]{};                  // per-slot DMA-issued flag so out-of-order consumers never drop peers
    const uint8_t* staged[kBufMax]{};   // the wanted bytes may start inside an aligned disk read
    // per-(fd, file_identity) cached unbuffered descriptors (fallback only; hot SSD path uses lock-free DirectFile)
    std::mutex direct_mu_;
    DirectFdCache directs;
    PrefillDirectReader direct_reader_;
    PrefillDirectReader pre_direct_reader_;
    IoBudgetPacer pacer_;
    int direct_inflight_ = kIoThreads;
    int pre_direct_inflight_ = 8;
    size_t direct_burst_bytes_ = SIZE_MAX;
    size_t pre_direct_burst_bytes_ = SIZE_MAX;
    size_t direct_inflight_bytes_ = PrefillDirectReader::kDefaultMaxInflightBytes;
    size_t pre_direct_inflight_bytes_ = PrefillDirectReader::kDefaultMaxInflightBytes;
    bool main_use_direct_ = false;
    bool pre_use_direct_ = false;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one)
    std::atomic<uint64_t> head{0};
    std::atomic<int> active{0};
    std::atomic<bool> main_abort{false};
    uint32_t gen = 0;

    // Non-blocking lookahead prefetch lane using dedicated slots [kRing, kBufMax) and dedicated worker threads so
    // main-ring `ring.acquire()` backpressure can never starve or AB-BA deadlock `wait_prefetch()`.
    std::vector<Job> pre_jobs;
    std::atomic<int> pre_ready[kPrefetchSlots]{};
    std::atomic<uint64_t> pre_head{0};
    std::atomic<int> pre_active{0};
    std::atomic<bool> pre_abort{false};
    uint32_t pre_gen = 0;

    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;

    bool pre_quit = false;
    std::mutex pre_mu;
    std::condition_variable pre_cv;
    std::vector<std::thread> pre_threads;

    std::mutex alloc_mu_;
    int device = -1;

    bool init(size_t blob_bytes, int nthreads);
    ~Stager();
    void work(int tid);
    void work_prefetch(int tid);
    void ensure_range(size_t first, size_t end);
    void open_directs(const std::vector<Job>& js);
    const uint8_t* read_job(const Job& jb, uint8_t* dst, int j, bool allow_ahead);
    int claim(uint32_t g);
    int claim_prefetch(uint32_t g);
    /// A layer's jobs; the previous layer's are finished (finish()).
    void start(std::vector<Job>&& js);
    /// Job j's bytes, in a pinned buffer (waits for the copy/read).
    const uint8_t* wait(int j);
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    cudaError_t issued_one(int j, cudaStream_t copy);
    /// No main-ring job is running after this (the end of a layer, or an early return in the middle of one).
    void finish();

    /// Asynchronous next-layer lookahead prefetch into dedicated slots [kRing, kBufMax) (at most kPrefetchSlots jobs).
    void start_prefetch(std::vector<Job>&& js);
    const uint8_t* wait_prefetch(int slot);
    cudaError_t issued_prefetch(int slot, cudaStream_t copy);
    void finish_prefetch();
};
// A stager job for the expert's blob `b`: read from the model file when that is where it lives.
Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes);

}  // namespace basalt::prefill

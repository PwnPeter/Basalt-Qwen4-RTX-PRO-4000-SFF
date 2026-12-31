// tests/models/qwen4exp/wave1_optimizations_test.cpp - CPU unit tests for merged Wave 1 optimizations:
// slow-link multi-job CPU prefill splitting, non-blocking async loan return gating, batch PLE overlap schedule,
// per-(fd, file_identity) unbuffered descriptor caching, and lazy CheckpointPool backing.
#include "basalt/core/conversation_pool.hpp"
#include "basalt/platform/file.hpp"
#include "models/qwen4exp/decode/verify/batch_ple_policy.hpp"
#include "models/qwen4exp/prefill/cpu_prefill_policy.hpp"
#include "models/qwen4exp/prefill/direct_fd_cache.hpp"
#include "models/qwen4exp/prefill/stage_ring.hpp"
#include "models/qwen4exp/serve/loan_moves.hpp"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void test_cpu_prefill_policy() {
    using namespace basalt::prefill;
    constexpr int32_t M = basalt::kernels::cpu::MAXT;
    constexpr uint64_t kNvfp4Blob = 1050ull << 10;
    constexpr uint64_t kMxfp8Blob = 2100ull << 10;

    // Fast links and unknown link speed preserve the base MAXT cap.
    check(cpu_prefill_row_cap(0.0, kMxfp8Blob) == M, "cpu_prefill_row_cap: unknown link keeps MAXT");
    check(cpu_prefill_row_cap(16.0, kMxfp8Blob) == M, "cpu_prefill_row_cap: >=16 GB/s link keeps MAXT");
    check(cpu_prefill_row_cap(28.0, kNvfp4Blob) == M, "cpu_prefill_row_cap: 28 GB/s link keeps MAXT");

    // Slow PCIe 4.0 x4 (7.2 GB/s) widens candidate cap: 2*MAXT (NVFP4) and 3*MAXT (MXFP8).
    check(cpu_prefill_row_cap(7.2, kNvfp4Blob) == 2 * M, "cpu_prefill_row_cap: 7.2 GB/s NVFP4 allows 2*MAXT");
    check(cpu_prefill_row_cap(7.2, kMxfp8Blob) == 3 * M, "cpu_prefill_row_cap: 7.2 GB/s MXFP8 allows 3*MAXT");

    // Disjoint contiguous job partitioning for 0, 1, 8, 9, 16, 17, 24 rows.
    check(cpu_prefill_job_slices(0, M).empty(), "cpu_prefill_job_slices: 0 rows -> empty");
    for (int32_t total : {1, M - 1, M, M + 1, 2 * M, 2 * M + 1, 3 * M}) {
        const auto slices = cpu_prefill_job_slices(total, M);
        int32_t covered = 0;
        bool valid = !slices.empty();
        for (const CpuJobSlice& sl : slices) {
            if (sl.offset != covered || sl.nt < 1 || sl.nt > M) valid = false;
            covered += sl.nt;
        }
        check(valid && covered == total, "cpu_prefill_job_slices: exact disjoint coverage");
    }
}

void test_async_loan_return_policy() {
    using namespace basalt::models::qwen4exp::serve;
    check(!loan_return_must_wait(false, false, true),
          "loan_return_must_wait: non-blocking when partial-residency CPU misses active and no error/pending upload");
    check(loan_return_must_wait(true, false, true),
          "loan_return_must_wait: waits when residency upload is pending");
    check(loan_return_must_wait(false, true, true),
          "loan_return_must_wait: waits when copy error latched");
    check(loan_return_must_wait(false, false, false),
          "loan_return_must_wait: waits when verifier cannot serve lent misses on CPU");
    check(!loan_return_allow_adapt(true), "loan_return_allow_adapt: defers adaptive ranking during active loan return");
    check(loan_return_allow_adapt(false), "loan_return_allow_adapt: allows adaptive ranking once loan return finishes");
}

void test_batch_ple_schedule() {
    using namespace basalt::core;
    check(batch_ple_schedule(false, false, 0) == BatchPleSchedule::None, "batch_ple_schedule: disabled -> None");
    check(batch_ple_schedule(true, true, 0) == BatchPleSchedule::DeferPostLaunch,
          "batch_ple_schedule: all-resident lb=0 -> DeferPostLaunch");
    check(batch_ple_schedule(true, false, 0) == BatchPleSchedule::DeferAtLayer0,
          "batch_ple_schedule: partial-residency lb=0 -> DeferAtLayer0");
    check(batch_ple_schedule(true, false, 1) == BatchPleSchedule::SyncBeforeLaunch,
          "batch_ple_schedule: stage lb>0 -> SyncBeforeLaunch");
    check(batch_ple_schedule(true, true, 1) == BatchPleSchedule::SyncBeforeLaunch,
          "batch_ple_schedule: all-resident stage lb>0 -> SyncBeforeLaunch");
}

void test_direct_fd_cache_and_ring() {
    using basalt::prefill::detail::DirectFdCache;
    using basalt::prefill::detail::StageRing;
    namespace fs = std::filesystem;

    // Verify dynamic StageRing sizing for RAM (32) vs O_DIRECT file-tier (64) plus non-blocking try_acquire/cancelled.
    check(StageRing::kMemDepth == 32 && StageRing::kFileDepth == 64 && StageRing::depth == 64,
          "StageRing: 32 RAM / 64 file depths");
    check(StageRing::buffers(64, StageRing::kMemDepth) == 32, "StageRing::buffers clamps RAM tier to 32");
    check(StageRing::buffers(96, StageRing::kFileDepth) == 64, "StageRing::buffers expands file tier to 64");
    {
        StageRing r;
        r.reset(4);
        check(r.try_acquire(0) && !r.try_acquire(4) && !r.cancelled(0),
              "StageRing::try_acquire: slot 0 free for gen 0, busy for gen 1");
        r.publish(0);
        check(!r.try_acquire(0) && r.ready(0), "StageRing::publish transitions slot 0 from acquire to ready");
        r.issued(0);
        check(r.try_acquire(4), "StageRing::issued advances slot 0 to gen 1 for non-blocking acquire");
        r.cancel();
        check(r.cancelled(4) && !r.try_acquire(4) && !r.acquire(4),
              "StageRing::cancel marks all slots cancelled and rejects both try_acquire and acquire");
    }

    const fs::path p1 = fs::temp_directory_path() / "basalt_w1_direct_cache_1.bin";
    const fs::path p2 = fs::temp_directory_path() / "basalt_w1_direct_cache_2.bin";
    {
        std::vector<uint8_t> data(8192, 0x3C);
        std::ofstream f1(p1, std::ios::binary | std::ios::trunc);
        f1.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
        std::ofstream f2(p2, std::ios::binary | std::ios::trunc);
        data[0] = 0x7A;
        f2.write(reinterpret_cast<const char*>(data.data()), (std::streamsize) data.size());
        check((bool) f1 && (bool) f2, "DirectFdCache: created temp files");
    }
    struct Cleanup {
        fs::path a, b;
        int fd1 = -1, fd2 = -1;
        ~Cleanup() {
            if (fd1 >= 0) basalt::platform::close_fd(fd1);
            if (fd2 >= 0) basalt::platform::close_fd(fd2);
            std::error_code ec;
            fs::remove(a, ec);
            fs::remove(b, ec);
        }
    } c{p1, p2};

    c.fd1 = basalt::platform::open_fd_utf8(p1.string());
    c.fd2 = basalt::platform::open_fd_utf8(p2.string());
    check(c.fd1 >= 0 && c.fd2 >= 0 && c.fd1 != c.fd2, "DirectFdCache: opened distinct fds");

    DirectFdCache cache;
    check(cache.ensure(-1) == -1 && cache.find(-1) == -1, "DirectFdCache: invalid fd returns -1");
    const int d1_first = cache.ensure(c.fd1);
    const int d1_second = cache.ensure(c.fd1);
    check(d1_first == d1_second && cache.find(c.fd1) == d1_first,
          "DirectFdCache: reuses cached unbuffered handle across layers for same file_identity");
    const int d2 = cache.ensure(c.fd2);
    check(cache.size() == 2 && cache.find(c.fd2) == d2,
          "DirectFdCache: tracks multiple distinct backing descriptors independently");
    cache.clear();
    check(cache.size() == 0 && cache.find(c.fd1) == -1 && cache.find(c.fd2) == -1,
          "DirectFdCache: clear releases all cached descriptors");
}

struct TrackPin {
    static inline std::atomic<int> pins{0};
    static inline std::atomic<int> unpins{0};
    static bool pin(void*, size_t) {
        pins.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    static void unpin(void*) {
        unpins.fetch_add(1, std::memory_order_relaxed);
    }
};

void test_checkpoint_pool_lazy() {
    using basalt::core::CheckpointPool;
    using basalt::core::HostPin;
    constexpr size_t kBlock = 4ull << 20;   // 4 MiB test blocks
    const HostPin pin{&TrackPin::pin, &TrackPin::unpin};

    const size_t res0 = CheckpointPool::reserved_bytes();
    const size_t lock0 = CheckpointPool::locked_bytes();
    const size_t lazy0 = CheckpointPool::lazy_budget_bytes();
    const int p0 = TrackPin::pins.load();

    // Reserve 1 eager + 3 lazy = 4 total blocks.
    check(CheckpointPool::reserve_lazy(kBlock, 1, 4, &pin), "CheckpointPool::reserve_lazy succeeds");
    check(TrackPin::pins.load() == p0 + 1, "CheckpointPool::reserve_lazy pins only eager blocks at startup");
    check(CheckpointPool::reserved_bytes() == res0 + kBlock,
          "CheckpointPool::reserve_lazy commits only eager block bytes initially");
    check(CheckpointPool::locked_bytes() == lock0 + kBlock,
          "CheckpointPool::reserve_lazy locks only eager block bytes initially");
    check(CheckpointPool::lazy_budget_bytes() == lazy0 + 3 * kBlock,
          "CheckpointPool::reserve_lazy records remaining blocks in lazy budget");

    // 1st take uses the eager block (no extra pin).
    void* b1 = CheckpointPool::take(kBlock);
    check(b1 != nullptr && TrackPin::pins.load() == p0 + 1,
          "CheckpointPool::take #1 serves from eager block without extra pin");

    // 2nd take materializes 1 lazy block on demand and pins it.
    void* b2 = CheckpointPool::take(kBlock);
    check(b2 != nullptr && TrackPin::pins.load() == p0 + 2 && CheckpointPool::reserved_bytes() == res0 + 2 * kBlock &&
              CheckpointPool::lazy_budget_bytes() == lazy0 + 2 * kBlock,
          "CheckpointPool::take #2 materializes and pins one lazy block on demand");

    // 3rd take of half-block materializes 1 lazy block and splits remainder; 4th half-block reuses remainder (no extra pin!).
    void* b3a = CheckpointPool::take(kBlock / 2);
    void* b3b = CheckpointPool::take(kBlock / 2);
    check(b3a != nullptr && b3b != nullptr && TrackPin::pins.load() == p0 + 3 &&
              CheckpointPool::lazy_budget_bytes() == lazy0 + kBlock,
          "CheckpointPool::take splits lazily materialized block and reuses remainder without consuming extra slot");

    // Return all blocks and re-take: served entirely from now-reserved pool with zero additional pins.
    CheckpointPool::give(b1, kBlock);
    CheckpointPool::give(b2, kBlock);
    CheckpointPool::give(b3a, kBlock / 2);
    CheckpointPool::give(b3b, kBlock / 2);
    void* r1 = CheckpointPool::take(kBlock);
    void* r2 = CheckpointPool::take(kBlock);
    void* r3 = CheckpointPool::take(kBlock);
    check(r1 != nullptr && r2 != nullptr && r3 != nullptr && TrackPin::pins.load() == p0 + 3,
          "CheckpointPool::give coalesces split lazy block and reuses all 3 blocks without extra pinning");
    CheckpointPool::give(r1, kBlock);
    CheckpointPool::give(r2, kBlock);
    CheckpointPool::give(r3, kBlock);
}

}  // namespace

int main() {
    test_cpu_prefill_policy();
    test_async_loan_return_policy();
    test_batch_ple_schedule();
    test_direct_fd_cache_and_ring();
    test_checkpoint_pool_lazy();
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

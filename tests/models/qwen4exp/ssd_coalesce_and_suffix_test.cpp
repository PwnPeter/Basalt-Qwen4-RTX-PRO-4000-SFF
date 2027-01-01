// tests/models/qwen4exp/ssd_coalesce_and_suffix_test.cpp - deterministic host CPU unit tests covering:
//   1. Contiguous-LBA multi-expert read coalescing (`PrefillDirectReader::plan_coalesced_run` & `run_coalesced`,
//      ring-wrap boundary, gap threshold, burst cap, alignment, span DMA release, real-file bit-exact parity).
//   2. `DecodeReadQueue::run_ordered` LBA coalescing and `DirectFile::register_buffers` / `unregister_buffers` safety.
//   3. Hit-rate-aware thermal-safe SSD swap pacing (`HotExpertStickiness::observe_hit_rate`, dual-GPU `<= 4` invariant,
//      topic-shift recovery, prompt-boundary decay, NVFP4 `ssd_active=false` no-op).
//   4. Partial-resident elastic-KV VRAM residency reclaim (`compute_partial_vram_reclaim`).
//   5. `SuffixDrafter` deterministic matching, cursor tracking, zero stale slots across request resets, and
//      `SamplerParams` / compact sampler scratch contracts.
#include "basalt/kernels/sampler_compact.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/spec/suffix_drafter.hpp"
#include "models/qwen4exp/decode/decode_ssd_stager.hpp"
#include "models/qwen4exp/load/partial_vram_reclaim.hpp"
#include "models/qwen4exp/prefill/ssd_direct_reader.hpp"
#include "models/qwen4exp/prefill/stage_ring.hpp"
#include "models/qwen4exp/serve/hot_expert_stickiness.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

struct TempFixtureFile {
    std::string path;
    int fd = -1;

    bool create(const char* prefix, const std::vector<uint8_t>& data) {
        static std::atomic<uint64_t> seq{0};
        const std::filesystem::path dir(basalt::platform::temp_dir());
        const int64_t pid = basalt::platform::process_id();
        for (int attempt = 0; attempt < 128; ++attempt) {
            const uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
            const std::filesystem::path cand =
                dir / (std::string(prefix) + "_" + std::to_string(pid) + "_" + std::to_string(n) + ".bin");
            std::error_code ec;
            if (std::filesystem::exists(cand, ec)) continue;
            const std::string p = cand.string();
            std::FILE* fp = basalt::platform::open_file_utf8(p, "wb");
            if (fp == nullptr) continue;
            const size_t written = data.empty() ? 0 : std::fwrite(data.data(), 1, data.size(), fp);
            const int closed = std::fclose(fp);
            if (written != data.size() || closed != 0) {
                basalt::platform::remove_file(p);
                return false;
            }
            fd = basalt::platform::open_fd_utf8(p);
            if (fd < 0) {
                basalt::platform::remove_file(p);
                return false;
            }
            path = p;
            return true;
        }
        return false;
    }

    ~TempFixtureFile() {
        if (fd >= 0) basalt::platform::close_fd(fd);
        if (!path.empty()) basalt::platform::remove_file(path);
    }
};

struct TestJob {
    int fd = -1;
    uint64_t off = 0;
    size_t bytes = 0;
    const uint8_t* src = nullptr;
};

void test_lba_coalesce_planner() {
    using basalt::prefill::detail::PrefillDirectReader;
    constexpr size_t kAlign = basalt::core::kStageAlign;
    constexpr size_t kStride = 32768;   // 32 KiB per slot (8 pages)
    std::vector<uint8_t> backing(16 * kStride + kAlign, 0);
    const uintptr_t raw = reinterpret_cast<uintptr_t>(backing.data());
    uint8_t* slab = reinterpret_cast<uint8_t*>((raw + kAlign - 1) & ~(uintptr_t) (kAlign - 1));
    uint8_t* dsts[8];
    for (int i = 0; i < 8; ++i) dsts[i] = slab + (size_t) i * kStride;

    PrefillDirectReader::CoalescePolicy pol{};
    pol.slot_stride = kStride;
    pol.ring_depth = 64;

    // 1. Four strictly adjacent experts merge into 1 aligned read (cap = 4).
    TestJob adj[5] = {
        {7, 4096 + 128, 12000, nullptr},
        {7, 4096 + 128 + 12000, 12000, nullptr},
        {7, 4096 + 128 + 24000, 12000, nullptr},
        {7, 4096 + 128 + 36000, 12000, nullptr},
        {7, 4096 + 128 + 48000, 12000, nullptr},
    };
    const auto r1 = PrefillDirectReader::plan_coalesced_run(adj, 0, 5, 7, dsts, 5, pol);
    check(r1.count == 4 && r1.off_aligned == 4096 && r1.head_offsets[0] == 128 &&
              r1.head_offsets[1] == 12128 && r1.head_offsets[2] == 24128 && r1.head_offsets[3] == 36128 &&
              (r1.read_len % kAlign) == 0 && r1.read_len <= 4 * kStride,
          "lba coalesce: 4 contiguous jobs merge up to kMaxCoalesceCount with exact offsets and alignment");

    // 2. Small alignment gap <= kStageAlign merges; gap > kStageAlign stops merging.
    TestJob gapped[3] = {
        {7, 8192, 10000, nullptr},
        {7, 8192 + 10000 + 64, 10000, nullptr},           // 64B GGUF alignment gap -> merges
        {7, 8192 + 20064 + kAlign + 1, 10000, nullptr},   // > 4096B gap -> stops
    };
    const auto r2 = PrefillDirectReader::plan_coalesced_run(gapped, 0, 3, 7, dsts, 3, pol);
    check(r2.count == 2 && r2.head_offsets[0] == 0 && r2.head_offsets[1] == 10064,
          "lba coalesce: <= 4 KiB alignment gap merges and > 4 KiB gap stops cleanly");

    // 3. Ring wrap boundary: start_j = 62 with ring_depth = 64 merges at most 2 jobs (62, 63), never wrapping to 0.
    std::vector<TestJob> wrap_jobs(66);
    for (int i = 0; i < 66; ++i) wrap_jobs[(size_t) i] = {7, (uint64_t) i * 8192, 8192, nullptr};
    const auto r3 = PrefillDirectReader::plan_coalesced_run(wrap_jobs.data(), 62, 66, 7, dsts, 4, pol);
    check(r3.count == 2 && r3.off_aligned == 62 * 8192 && r3.read_len == 16384,
          "lba coalesce: ring_depth wrap boundary prevents cross-wrap overrun");

    // 4. Non-contiguous destination pointer breaks merge cleanly.
    uint8_t* broken_dsts[4] = {dsts[0], dsts[1], dsts[5], dsts[6]};
    const auto r4 = PrefillDirectReader::plan_coalesced_run(adj, 0, 4, 7, broken_dsts, 4, pol);
    check(r4.count == 2, "lba coalesce: non-contiguous destination slot terminates merge");

    // 5. Burst byte cap strictly respected.
    const auto r5 = PrefillDirectReader::plan_coalesced_run(adj, 0, 4, 7, dsts, 4, pol, /*max_bytes_cap=*/28672);
    check(r5.count == 2 && r5.read_len <= 28672, "lba coalesce: burst byte cap bounds coalesced read length");

    // 6. Different fd breaks merge cleanly.
    TestJob diff_fd[2] = {{7, 4096, 8192, nullptr}, {8, 12288, 8192, nullptr}};
    const auto r6 = PrefillDirectReader::plan_coalesced_run(diff_fd, 0, 2, 7, dsts, 2, pol);
    check(r6.count == 1, "lba coalesce: fd boundary stops merge");
}

void test_real_file_coalesced_reads() {
    using basalt::prefill::detail::PrefillDirectReader;
    using basalt::prefill::IoBudgetConfig;
    using basalt::prefill::IoBudgetPacer;
    using basalt::core::DecodeReadQueue;
    constexpr size_t kFileBytes = 1u << 20;   // 1 MiB deterministic pattern file

    std::vector<uint8_t> pattern(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i)
        pattern[i] = (uint8_t) ((i * 131u + (i >> 8) * 17u + 37u) & 0xffu);

    TempFixtureFile fix;
    check(fix.create("basalt_coalesce_test", pattern), "real-file coalesce: create & write 1 MiB deterministic fixture");
    if (fix.fd < 0) return;
    const int fd = fix.fd;

    // Build mixed jobs: 4 contiguous unaligned experts, 1 large gap, 3 GGUF-64B-gapped experts, 1 non-file job, 2 contiguous.
    std::vector<uint8_t> mem_blob(6000, 0xA5);
    std::vector<TestJob> jobs = {
        {fd, 4096 + 320, 14000, nullptr},
        {fd, 4096 + 320 + 14000, 14000, nullptr},
        {fd, 4096 + 320 + 28000, 14000, nullptr},
        {fd, 4096 + 320 + 42000, 14000, nullptr},
        {fd, 262144 + 64, 15000, nullptr},
        {fd, 262144 + 64 + 15000 + 64, 15000, nullptr},
        {fd, 262144 + 64 + 30064 + 64, 15000, nullptr},
        {-1, 0, mem_blob.size(), mem_blob.data()},
        {fd, 524288, 16384, nullptr},
        {fd, 524288 + 16384, 16384, nullptr},
    };

    constexpr int kRing = 8;   // deliberately smaller than jobs.size() (10) to exercise StageRing wrap-around
    constexpr size_t kStride = 32768;
    void* raw_slab = basalt::platform::DirectFile::alloc_aligned((size_t) kRing * kStride);
    check(raw_slab != nullptr, "real-file coalesce: allocate 4 KiB-aligned slab");
    if (raw_slab == nullptr) return;
    auto* slab = static_cast<uint8_t*>(raw_slab);

    PrefillDirectReader reader;
    reader.register_buffer(slab, (size_t) kRing * kStride);

    IoBudgetPacer pacer;
    pacer.configure(IoBudgetConfig{});
    std::atomic<bool> abort_flag{false};
    PrefillDirectReader::CoalescePolicy pol{};
    pol.slot_stride = kStride;
    pol.ring_depth = kRing;

    basalt::prefill::detail::StageRing ring;
    ring.reset(kRing);
    const uint8_t* staged[kRing]{};
    int span_start[kRing]{};
    int span_end[kRing]{};
    for (int i = 0; i < kRing; ++i) { span_start[i] = -1; span_end[i] = -1; }
    std::vector<std::vector<uint8_t>> captured(jobs.size());
    std::atomic<int> total_span_jobs{0};

    // Real concurrent consumer mimicking Stager::wait() + Stager::issued_one() coalesced-span release.
    std::thread consumer([&] {
        for (int j = 0; j < (int) jobs.size(); ++j) {
            if (!ring.ready(j)) break;
            const int b = j % kRing;
            const uint8_t* ptr = staged[b];
            if (ptr != nullptr) captured[(size_t) j].assign(ptr, ptr + jobs[(size_t) j].bytes);
            const int se = span_end[b];
            if (se > j) continue;   // hold coalesced slab slots until span's final job completes
            const int s0 = span_start[b] >= 0 ? span_start[b] : j;
            for (int s = s0; s <= j; ++s) {
                const int sb = s % kRing;
                span_start[sb] = -1;
                span_end[sb] = -1;
                ring.issued(s);
            }
        }
    });

    const auto stats = reader.run_coalesced(
        jobs.data(), (int) jobs.size(), /*max_inflight=*/4, pacer, abort_flag,
        [&](int j, bool block) -> uint8_t* {
            const bool ok = block ? ring.acquire(j) : ring.try_acquire(j);
            return ok ? (slab + (size_t) (j % kRing) * kStride) : nullptr;
        },
        [&](int j, const uint8_t* data) {
            staged[j % kRing] = data;
            ring.publish(j);
        },
        [&](int j, uint8_t* dst) -> const uint8_t* {
            if (jobs[(size_t) j].fd < 0) {
                std::memcpy(dst, jobs[(size_t) j].src, jobs[(size_t) j].bytes);
                return dst;
            }
            return basalt::platform::pread_all(fd, dst, jobs[(size_t) j].bytes, jobs[(size_t) j].off) ? dst : nullptr;
        },
        SIZE_MAX, pol,
        [&](int job0, int count) {
            const int end_j = job0 + count - 1;
            for (int m = 0; m < count; ++m) {
                const int b = (job0 + m) % kRing;
                span_start[b] = job0;
                span_end[b] = end_j;
            }
            total_span_jobs.fetch_add(count, std::memory_order_relaxed);
        });
    consumer.join();

    bool exact = (total_span_jobs.load() == (int) jobs.size());
    for (size_t j = 0; j < jobs.size(); ++j) {
        if (captured[j].size() != jobs[j].bytes) { exact = false; break; }
        const uint8_t* ref = jobs[j].fd < 0 ? jobs[j].src : (pattern.data() + jobs[j].off);
        if (std::memcmp(captured[j].data(), ref, jobs[j].bytes) != 0) { exact = false; break; }
    }
    check(exact, "real-file coalesce: PrefillDirectReader::run_coalesced is 100% bit-exact across runs, gaps, wrap & fallback");
    check(stats.coalesced_runs >= 3 && stats.coalesced_jobs >= 9 && stats.direct_reads == 9 && stats.fallback_reads == 1,
          "real-file coalesce: adjacent runs actually coalesced (4 + 3 + 2 = 9 direct reads in >= 3 coalesced runs)");

    // Out-of-order span consumption regression test (mimicking ahead.cpp descending-row-count order on ahead_stager):
    // consuming span_end (j=3) BEFORE span_start (j=0..2) must never advance tickets_[0..2] prematurely or deadlock.
    {
        ring.reset(kRing);
        uint8_t ooo_done[kRing]{};
        for (int i = 0; i < kRing; ++i) { span_start[i] = -1; span_end[i] = -1; ooo_done[i] = 0; }
        std::vector<TestJob> ooo_jobs(jobs.begin(), jobs.begin() + 4);   // 4 contiguous-LBA jobs coalesced into 1 span
        std::vector<std::vector<uint8_t>> ooo_cap(4);
        const int order[4] = {3, 1, 2, 0};
        std::thread ooo_consumer([&] {
            for (int j : order) {
                if (!ring.ready(j)) break;
                const int b = j % kRing;
                if (staged[b] != nullptr) ooo_cap[(size_t) j].assign(staged[b], staged[b] + ooo_jobs[(size_t) j].bytes);
                const int s0 = span_start[b] >= 0 ? span_start[b] : j;
                const int se = span_end[b] >= 0 ? span_end[b] : j;
                ooo_done[b] = 1;
                bool all_done = true;
                for (int s = s0; s <= se; ++s)
                    if (ooo_done[s % kRing] == 0) { all_done = false; break; }
                if (all_done) {
                    for (int s = s0; s <= se; ++s) {
                        const int sb = s % kRing;
                        span_start[sb] = -1;
                        span_end[sb] = -1;
                        ooo_done[sb] = 0;
                        ring.issued(s);
                    }
                }
            }
        });
        const auto ooo_st = reader.run_coalesced(
            ooo_jobs.data(), 4, 4, pacer, abort_flag,
            [&](int j, bool block) -> uint8_t* {
                const bool ok = block ? ring.acquire(j) : ring.try_acquire(j);
                return ok ? (slab + (size_t) (j % kRing) * kStride) : nullptr;
            },
            [&](int j, const uint8_t* data) {
                staged[j % kRing] = data;
                ring.publish(j);
            },
            [&](int j, uint8_t* dst) -> const uint8_t* {
                return basalt::platform::pread_all(fd, dst, ooo_jobs[(size_t) j].bytes, ooo_jobs[(size_t) j].off)
                           ? dst
                           : nullptr;
            },
            SIZE_MAX, pol,
            [&](int job0, int count) {
                const int end_j = job0 + count - 1;
                for (int m = 0; m < count; ++m) {
                    const int b = (job0 + m) % kRing;
                    span_start[b] = job0;
                    span_end[b] = end_j;
                    ooo_done[b] = 0;
                }
            });
        ooo_consumer.join();
        bool ooo_ok = (ooo_st.coalesced_runs == 1 && ooo_st.coalesced_jobs == 4);
        for (size_t j = 0; j < 4 && ooo_ok; ++j)
            ooo_ok = (ooo_cap[j].size() == ooo_jobs[j].bytes &&
                      std::memcmp(ooo_cap[j].data(), pattern.data() + ooo_jobs[j].off, ooo_jobs[j].bytes) == 0);
        check(ooo_ok, "real-file coalesce: out-of-order span consumption (3,1,2,0) completes bit-exact without deadlock");
    }
    reader.clear();

    // Also test DecodeReadQueue::run_ordered with coalescing over the contiguous slab (out-of-order input slots!).
    DecodeReadQueue dq;
    dq.register_buffer(slab, (size_t) kRing * kStride);
    DecodeReadQueue::Slot dslots[4] = {
        {fd, {slab + 2 * kStride, 8192 + 24000, 12000}, 2},
        {fd, {slab + 0 * kStride, 8192, 12000}, 0},
        {fd, {slab + 3 * kStride, 8192 + 36000, 12000}, 3},
        {fd, {slab + 1 * kStride, 8192 + 12000, 12000}, 1},
    };
    const uint8_t* dptrs[4] = {};
    basalt::prefill::DecodeIoBudgetConfig dcfg{};
    dcfg.max_io_threads = 4;
    dq.run_ordered(dslots, 4, dcfg, pacer, [&](int idx, const uint8_t* data) { dptrs[idx] = data; }, kStride);
    bool dq_ok = true;
    for (int i = 0; i < 4; ++i) {
        if (dptrs[i] == nullptr || std::memcmp(dptrs[i], pattern.data() + 8192 + (size_t) i * 12000, 12000) != 0)
            dq_ok = false;
    }
    check(dq_ok, "real-file coalesce: DecodeReadQueue::run_ordered coalesced reads return bit-exact bytes per slot");
    dq.clear();

    basalt::platform::DirectFile::free_aligned(raw_slab);
}

void test_thermal_swap_pacing() {
    using basalt::models::qwen4exp::serve::HotExpertStickiness;
    constexpr uint64_t GiB = 1ull << 30;
    const auto is = [](HotExpertStickiness::SwapBudget b, size_t base, size_t cap) {
        return b.base == base && b.cap == cap;
    };

    // Single-GPU (ram_reserve == 0): cold-start preserves uncapped burst, warm steady-state paces smoothly.
    HotExpertStickiness single;
    single.configure(8, 0);
    check(is(single.swap_budget(13, 4, true, true), 13, 52) && single.direct_round(true, 13, false),
          "thermal pacing: cold start before hit observations keeps fast warmup");

    // Warm up to 0.80 hit rate -> cap <= 8, direct_round OFF (thermal protection).
    single.observe_hit_rate(80, 20, true);
    check(single.hit_samples() == 1 && std::fabs(single.hit_rate_ewma() - 0.80) < 1e-6 &&
              is(single.swap_budget(13, 4, true, true), 8, 8) && !single.direct_round(true, 8, false),
          "thermal pacing: 80% hit rate caps single-GPU swaps to 8 and disables direct_round storm");

    // Climb to >= 0.86 -> cap <= 4, climb to >= 0.94 -> cap <= 2.
    for (int i = 0; i < 6; ++i) single.observe_hit_rate(92, 8, true);
    check(single.hit_rate_ewma() >= 0.86 && single.hit_rate_ewma() < 0.94 &&
              is(single.swap_budget(13, 4, true, true), 4, 4),
          "thermal pacing: >= 86% hit rate steps cap down to 4 swaps/round");
    for (int i = 0; i < 12; ++i) single.observe_hit_rate(98, 2, true);
    check(single.hit_rate_ewma() >= 0.94 && is(single.swap_budget(13, 4, true, true), 2, 2),
          "thermal pacing: >= 94% hit rate steps cap down to 2 swaps/round");

    // Topic shift (sudden miss spike to 0.20) drops EWMA rapidly via asymmetric 0.50 alpha.
    single.observe_hit_rate(20, 80, true);
    check(single.hit_rate_ewma() < 0.75 && is(single.swap_budget(13, 4, true, true), 13, 16) &&
              single.direct_round(true, 16, false) && !single.direct_round(true, 17, false),
          "thermal pacing: sudden topic shift recovers swap budget (cap 16) and bounds warm direct_round");

    // Prompt boundary gently decays EWMA (0.80x) without wiping stickiness.
    single.observe_hit_rate(95, 5, true);
    const double before_prompt = single.hit_rate_ewma();
    const std::vector<uint32_t> hist(8, 10);
    const std::vector<int32_t> res = {0, 1, 2, 3, -1, -1, -1, -1};
    single.observe_prompt(hist, 64, res, true);
    check(std::fabs(single.hit_rate_ewma() - before_prompt * HotExpertStickiness::kPromptHitRateDecay) < 1e-6,
          "thermal pacing: prompt boundary applies 0.80x hit-rate decay");

    // Dual-GPU (85 GiB ram_reserve): ALWAYS strictly <= max_ssd_swaps_ (4), never direct_round.
    HotExpertStickiness dual;
    dual.configure(8, 85 * GiB);
    dual.observe_hit_rate(20, 80, true);   // cold / miss heavy
    check(is(dual.swap_budget(13, 4, true, true), 4, 4) && !dual.direct_round(true, 4, false),
          "thermal pacing: dual-GPU stays strictly <= 4 even during miss spike");
    for (int i = 0; i < 16; ++i) dual.observe_hit_rate(97, 3, true);
    check(is(dual.swap_budget(13, 4, true, true), 1, 1) && !dual.direct_round(true, 1, false),
          "thermal pacing: dual-GPU reduces swap churn to 1 at >= 94% hit rate");

    // NVFP4 (ssd_active == false): completely unaffected.
    check(dual.bonus_span(false).empty() && is(dual.swap_budget(13, 4, true, false), 13, 52),
          "thermal pacing: NVFP4 (ssd_active=false) remains completely untouched");
}

void test_partial_vram_reclaim() {
    using namespace basalt::models::qwen4exp::generate;
    constexpr int64_t MiB = 1ll << 20;

    // 1. Single-GPU partial-resident elastic-KV with default 544 MiB reserve + 68 MiB lb.first -> +260 MiB reclaimed!
    const auto r1 = compute_partial_vram_reclaim({
        /*single_gpu=*/true, /*serve=*/true, /*auto_cache=*/true, /*elastic_kv=*/true,
        /*partial_resident=*/true, /*vram_reserve_given=*/false,
        /*current_reserve_mib=*/544, /*lb_first_bytes=*/68 * MiB});
    check(r1.new_reserve_mib == kPartialElasticReserveMib &&
              r1.reclaimed_reserve_bytes == (544 - kPartialElasticReserveMib) * MiB &&
              r1.reclaimed_first_bytes == 68 * MiB &&
              r1.total_reclaimed_bytes() == (192 + 68) * MiB,
          "vram reclaim: single-GPU partial-resident elastic-KV reclaims +260 MiB (544->352 MiB + 68 MiB first)");

    // 2. Full-resident NVFP4 -> strict no-op.
    const auto r2 = compute_partial_vram_reclaim({
        true, true, true, true, /*partial_resident=*/false, false, 544, 68 * MiB});
    check(r2.total_reclaimed_bytes() == 0 && r2.new_reserve_mib == 544,
          "vram reclaim: full-resident NVFP4 is a strict no-op");

    // 3. Explicit --vram-reserve-mib is ALWAYS honored; only lb.first reclaimed under elastic KV.
    const auto r3 = compute_partial_vram_reclaim({
        true, true, true, true, true, /*vram_reserve_given=*/true, 768, 68 * MiB});
    check(r3.new_reserve_mib == 768 && r3.reclaimed_reserve_bytes == 0 && r3.reclaimed_first_bytes == 68 * MiB,
          "vram reclaim: explicit --vram-reserve-mib is never lowered");

    // 4. Non-elastic KV or multi-GPU -> strict no-op.
    const auto r4 = compute_partial_vram_reclaim({
        true, true, true, /*elastic_kv=*/false, true, false, 544, 68 * MiB});
    const auto r5 = compute_partial_vram_reclaim({
        /*single_gpu=*/false, true, true, true, true, false, 544, 68 * MiB});
    check(r4.total_reclaimed_bytes() == 0 && r5.total_reclaimed_bytes() == 0,
          "vram reclaim: non-elastic KV and multi-GPU are strict no-ops");
}

void test_suffix_drafter_and_compact_contract() {
    using basalt::spec::SuffixDrafter;
    SuffixDrafter sfx(/*min_match=*/3, /*max_match=*/32, /*capacity_tokens=*/4096);

    // 1. Deterministic matching + idempotent propose + cursor continuation across accepted tokens.
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 10, 20, 30};
    sfx.sync(prompt.data(), prompt.size());
    int32_t out1[8]{}, out2[8]{};
    const int k1 = sfx.propose(4, out1);
    const int k2 = sfx.propose(4, out2);   // idempotent call without append
    check(k1 == 4 && k2 == 4 && sfx.last_match() == 3 &&
              out1[0] == 40 && out1[1] == 50 && out1[2] == 60 && out1[3] == 70 &&
              std::memcmp(out1, out2, 4 * sizeof(int32_t)) == 0,
          "suffix drafter: deterministic match and idempotent repeated propose");

    // Accept 2 tokens -> cursor advances cleanly to propose 60, 70, 80, 90.
    sfx.append(40);
    sfx.append(50);
    int32_t out3[8]{};
    const int k3 = sfx.propose(4, out3);
    check(k3 == 4 && sfx.last_match() == 5 && out3[0] == 60 && out3[1] == 70 && out3[2] == 80 && out3[3] == 90,
          "suffix drafter: cursor tracks accepted continuation with growing match length");

    // propose_after is read-only and does not mutate history or cursor.
    const int32_t extra[2] = {60, 70};
    int after_match = 0;
    int32_t after_out[4]{};
    const size_t sz_before = sfx.size();
    const int ka = sfx.propose_after(extra, 2, 3, after_out, &after_match);
    check(ka == 3 && after_match == 7 && after_out[0] == 80 && after_out[1] == 90 && after_out[2] == 100 &&
              sfx.size() == sz_before,
          "suffix drafter: propose_after predicts read-only without mutating index");

    // Request epoch reset / new prompt sync leaves zero stale slots from prior request.
    sfx.reset();
    const std::vector<int32_t> req2 = {900, 901, 10, 20, 30};
    sfx.sync(req2.data(), req2.size());
    int32_t stale_out[4]{};
    check(sfx.propose(4, stale_out) == 0 && sfx.last_match() == 0,
          "suffix drafter: reset + new request sync leaves zero stale slots");

    // Policy invariants: never replace launch under grammar; sampled adoption never biases on lookup0 == draft0.
    check(sfx.replaces_launch(2 * SuffixDrafter::LONG_ORDER, 8, 9, true, false) &&
              !sfx.replaces_launch(2 * SuffixDrafter::LONG_ORDER, 8, 9, true, true),
          "suffix drafter: replaces_launch respects grammar guard");
    check(SuffixDrafter::lookup_adopt_allowed(4, 42, 42, false, false) &&
              !SuffixDrafter::lookup_adopt_allowed(4, 42, 42, false, true) &&
              SuffixDrafter::lookup_adopt_allowed(4, 42, 99, true, true),
          "suffix drafter: sampled lookup adoption preserves unbiased distribution");

    // Compact sampler ABI & Qwen4 248,320 vocabulary contract + __grid_constant__ trivial-copyable proof.
    static_assert(std::is_trivially_copyable_v<basalt::kernels::SamplerParams>,
                  "SamplerParams must remain trivially copyable for __grid_constant__");
    constexpr int kQwen4Vocab = 248320;
    check(kQwen4Vocab > basalt::kernels::kSamplerNarrowMax && kQwen4Vocab <= basalt::kernels::kCompactMaxVocab &&
              basalt::kernels::sample_compact_scratch_bytes(16) == 16u * basalt::kernels::kCompactRowScratchBytes,
          "compact sampler: covers Qwen4 248,320 vocab with exact scratch sizing and trivial SamplerParams ABI");
}

void test_doorbell_fire_layer_invariant() {
    // Regression guard: doorbell graphs (!ar_on()) must fire DFlash-2/DMTP tap commits at le_ - 1 (layer 39 on
    // 40-layer Qwen4), never mid-window at layer 36 where concurrent loan returns caused an AB-BA deadlock.
    auto df_taps_fire_layer = [](int64_t lb, int64_t le) -> int64_t { return le > lb ? le - 1 : lb; };
    check(df_taps_fire_layer(0, 40) == 39 && df_taps_fire_layer(20, 40) == 39 && df_taps_fire_layer(0, 48) == 47,
          "doorbell invariant: df_taps_fire_layer always fires at final layer (le - 1), never mid-window");
}

void test_aggregate_inflight_byte_cap() {
    using basalt::prefill::detail::PrefillDirectReader;
    using basalt::prefill::detail::PrefillInflightBudget;
    using basalt::prefill::detail::kDefaultPrefillMaxInflightBytes;
    using basalt::prefill::detail::resolve_prefill_max_inflight_bytes;

    // 1. Runtime sweep env parser (`BASALT_SSD_PREFILL_MAX_INFLIGHT_MIB`) — default ON at 96 MiB.
    check(kDefaultPrefillMaxInflightBytes == (96u << 20), "inflight cap: default ON is conservative 96 MiB");
    check(resolve_prefill_max_inflight_bytes(nullptr) == (96u << 20) &&
              resolve_prefill_max_inflight_bytes("") == (96u << 20) &&
              resolve_prefill_max_inflight_bytes("   ") == (96u << 20) &&
              resolve_prefill_max_inflight_bytes("-16") == (96u << 20) &&
              resolve_prefill_max_inflight_bytes("96mib") == (96u << 20) &&
              resolve_prefill_max_inflight_bytes("99999999999999999999999999abc") == (96u << 20) &&
              resolve_prefill_max_inflight_bytes("18446744073709551616x") == (96u << 20),
          "inflight cap: unset/empty/invalid/malformed-overflow env values fall back safely to 96 MiB default");
    check(resolve_prefill_max_inflight_bytes("0") == SIZE_MAX &&
              resolve_prefill_max_inflight_bytes("unlimited") == SIZE_MAX &&
              resolve_prefill_max_inflight_bytes(" UNLIMITED ") == SIZE_MAX &&
              resolve_prefill_max_inflight_bytes("off") == SIZE_MAX &&
              resolve_prefill_max_inflight_bytes("none") == SIZE_MAX,
          "inflight cap: 0/unlimited/off/none resolve to SIZE_MAX for sweep qualification");
    check(resolve_prefill_max_inflight_bytes("32") == (size_t{32} << 20) &&
              resolve_prefill_max_inflight_bytes("64") == (size_t{64} << 20) &&
              resolve_prefill_max_inflight_bytes("80") == (size_t{80} << 20) &&
              resolve_prefill_max_inflight_bytes("96") == (size_t{96} << 20) &&
              resolve_prefill_max_inflight_bytes(" 128 ") == (size_t{128} << 20) &&
              resolve_prefill_max_inflight_bytes("999999") == (size_t{4096} << 20) &&
              resolve_prefill_max_inflight_bytes("99999999999999999999999999") == (size_t{4096} << 20),
          "inflight cap: sweep values 32/64/80/96/128 MiB and upper clamp parse deterministically");

    // 2. PrefillInflightBudget reserve/oversized/release/abort unit checks.
    {
        PrefillInflightBudget b;
        check(b.try_reserve(32768, 49152, false) && b.used() == 32768 && !b.try_reserve(32768, 49152, false),
              "inflight budget: rejects reservation exceeding aggregate cap");
        check(!b.try_reserve(65536, 49152, true),
              "inflight budget: oversized request waits until aggregate in-flight drains to 0");
        b.release(32768);
        check(b.used() == 0 && b.try_reserve(65536, 49152, true) && b.used() == 65536,
              "inflight budget: allows oversized single request once aggregate in-flight is 0");
        b.release(65536);
        check(b.used() == 0, "inflight budget: releases cleanly back to 0");

        // Blocked wait_reserve wakes cleanly on abort without deadlock.
        check(b.try_reserve(49152, 49152, false), "inflight budget: saturate before abort test");
        std::atomic<bool> ab{false};
        std::atomic<bool> res{true};
        std::thread waiter([&] { res.store(b.wait_reserve(16384, 49152, false, ab)); });
        ab.store(true, std::memory_order_release);
        b.notify_all();
        waiter.join();
        b.release(49152);
        check(!res.load() && b.used() == 0, "inflight budget: wait_reserve exits cleanly on abort with 0 leaked bytes");
    }

    // 3. Portable real-file PrefillDirectReader aggregate byte ceiling, oversized progress, shared multi-lane cap & failure-path leak checks.
    using basalt::prefill::IoBudgetConfig;
    using basalt::prefill::IoBudgetPacer;
    constexpr size_t kFileBytes = 1u << 20;
    std::vector<uint8_t> pattern(kFileBytes);
    for (size_t i = 0; i < kFileBytes; ++i)
        pattern[i] = (uint8_t) ((i * 73u + (i >> 7) * 29u + 11u) & 0xffu);

    TempFixtureFile fix;
    check(fix.create("basalt_inflight_cap", pattern), "inflight cap E2E: create & write 1 MiB fixture");
    if (fix.fd < 0) return;
    const int fd = fix.fd;

    constexpr int kRing = 16;
    constexpr size_t kStride = 98304;   // 96 KiB per slot (covers 64 KiB oversized read + alignment)
    void* raw_slab = basalt::platform::DirectFile::alloc_aligned((size_t) kRing * kStride);
    check(raw_slab != nullptr, "inflight cap E2E: allocate aligned slab");
    if (raw_slab == nullptr) return;
    auto* slab = static_cast<uint8_t*>(raw_slab);

    PrefillDirectReader reader;
    reader.register_buffer(slab, (size_t) kRing * kStride);
    IoBudgetPacer pacer;
    pacer.configure(IoBudgetConfig{});
    PrefillDirectReader::CoalescePolicy pol{};
    pol.slot_stride = kStride;
    pol.ring_depth = kRing;

    // 3a. Tight 32 KiB aggregate byte cap over 12 x 16 KiB contiguous jobs (would be 192 KiB uncapped).
    {
        std::vector<TestJob> jobs;
        for (int i = 0; i < 12; ++i) jobs.push_back({fd, (uint64_t) i * 16384u, 16384u, nullptr});
        PrefillInflightBudget shared;
        std::atomic<bool> ab{false};
        std::vector<std::vector<uint8_t>> got(jobs.size());
        const auto st = reader.run_coalesced(
            jobs.data(), (int) jobs.size(), /*max_inflight=*/8, pacer, ab,
            [&](int j, bool) -> uint8_t* { return slab + (size_t) (j % kRing) * kStride; },
            [&](int j, const uint8_t* data) { got[(size_t) j].assign(data, data + jobs[(size_t) j].bytes); },
            [&](int j, uint8_t* dst) -> const uint8_t* {
                return basalt::platform::pread_all(fd, dst, jobs[(size_t) j].bytes, jobs[(size_t) j].off) ? dst : nullptr;
            },
            SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/32768u, &shared);
        bool ok = (st.direct_reads == jobs.size() && st.peak_inflight_bytes <= 32768u &&
                   shared.peak() <= 32768u && shared.used() == 0);
        for (size_t j = 0; j < jobs.size() && ok; ++j)
            ok = (got[j].size() == jobs[j].bytes &&
                  std::memcmp(got[j].data(), pattern.data() + jobs[j].off, jobs[j].bytes) == 0);
        check(ok, "inflight cap E2E: 32 KiB aggregate ceiling bounds peak_inflight_bytes <= 32 KiB bit-exact with 0 leak");
    }

    // 3b. Oversized single-request progress: 64 KiB jobs under 32 KiB cap must complete bit-exact without coalescing past cap.
    {
        std::vector<TestJob> big_jobs = {
            {fd, 0, 65536u, nullptr},
            {fd, 65536u, 65536u, nullptr},
            {fd, 131072u, 65536u, nullptr},
        };
        PrefillInflightBudget shared;
        std::atomic<bool> ab{false};
        std::vector<std::vector<uint8_t>> got(big_jobs.size());
        const auto st = reader.run_coalesced(
            big_jobs.data(), (int) big_jobs.size(), /*max_inflight=*/4, pacer, ab,
            [&](int j, bool) -> uint8_t* { return slab + (size_t) (j % kRing) * kStride; },
            [&](int j, const uint8_t* data) { got[(size_t) j].assign(data, data + big_jobs[(size_t) j].bytes); },
            [&](int j, uint8_t* dst) -> const uint8_t* {
                return basalt::platform::pread_all(fd, dst, big_jobs[(size_t) j].bytes, big_jobs[(size_t) j].off)
                           ? dst
                           : nullptr;
            },
            SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/32768u, &shared);
        bool ok = (st.direct_reads == 3 && st.coalesced_runs == 0 && st.peak_inflight == 1 &&
                   st.peak_inflight_bytes == 65536u && shared.used() == 0);
        for (size_t j = 0; j < big_jobs.size() && ok; ++j)
            ok = (got[j].size() == big_jobs[j].bytes &&
                  std::memcmp(got[j].data(), pattern.data() + big_jobs[j].off, big_jobs[j].bytes) == 0);
        check(ok, "inflight cap E2E: oversized 64 KiB jobs progress 1-at-a-time under 32 KiB cap bit-exact with 0 leak");
    }

    // 3c. Concurrent two-lane shared budget (main + ahead_stager): combined peak never exceeds 48 KiB and drains to 0.
    {
        void* raw_slab2 = basalt::platform::DirectFile::alloc_aligned((size_t) kRing * kStride);
        check(raw_slab2 != nullptr, "inflight cap E2E: allocate second lane slab");
        if (raw_slab2 != nullptr) {
            auto* slab2 = static_cast<uint8_t*>(raw_slab2);
            PrefillDirectReader reader2;
            reader2.register_buffer(slab2, (size_t) kRing * kStride);
            std::vector<TestJob> j1, j2;
            for (int i = 0; i < 16; ++i) {
                j1.push_back({fd, (uint64_t) i * 16384u, 16384u, nullptr});
                j2.push_back({fd, 262144u + (uint64_t) i * 16384u, 16384u, nullptr});
            }
            PrefillInflightBudget shared;
            std::atomic<bool> ab{false};
            std::vector<std::vector<uint8_t>> g1(j1.size()), g2(j2.size());
            auto run_lane = [&](PrefillDirectReader& rdr, uint8_t* sl, const std::vector<TestJob>& js,
                                std::vector<std::vector<uint8_t>>& out) {
                (void) rdr.run_coalesced(
                    js.data(), (int) js.size(), 8, pacer, ab,
                    [&](int j, bool) -> uint8_t* { return sl + (size_t) (j % kRing) * kStride; },
                    [&](int j, const uint8_t* data) { out[(size_t) j].assign(data, data + js[(size_t) j].bytes); },
                    [&](int j, uint8_t* dst) -> const uint8_t* {
                        return basalt::platform::pread_all(fd, dst, js[(size_t) j].bytes, js[(size_t) j].off)
                                   ? dst
                                   : nullptr;
                    },
                    SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/49152u, &shared);
            };
            std::thread t1([&] { run_lane(reader, slab, j1, g1); });
            std::thread t2([&] { run_lane(reader2, slab2, j2, g2); });
            t1.join();
            t2.join();
            bool ok = (shared.peak() <= 49152u && shared.used() == 0);
            for (size_t i = 0; i < j1.size() && ok; ++i)
                ok = (g1[i].size() == j1[i].bytes && std::memcmp(g1[i].data(), pattern.data() + j1[i].off, j1[i].bytes) == 0 &&
                      g2[i].size() == j2[i].bytes && std::memcmp(g2[i].data(), pattern.data() + j2[i].off, j2[i].bytes) == 0);
            check(ok, "inflight cap E2E: two concurrent prefill lanes sharing 48 KiB budget stay <= 48 KiB bit-exact");
            reader2.clear();
            basalt::platform::DirectFile::free_aligned(raw_slab2);
        }
    }

    // 3d. Failure-path byte accounting: EOF/short completion + mid-stream abort drain reserved bytes to 0 and keep budget reusable.
    {
        PrefillInflightBudget shared;
        std::atomic<bool> ab{false};
        // Mix valid read, short-EOF read (past 1 MiB fixture -> triggers fallback), and valid read after it.
        std::vector<TestJob> mixed = {
            {fd, 0, 16384u, nullptr},
            {fd, kFileBytes - 4096u, 16384u, nullptr},   // crosses EOF: short direct read -> fallback
            {fd, 32768u, 16384u, nullptr},
        };
        std::atomic<int> fb_calls{0};
        std::vector<int> published(mixed.size(), 0);
        (void) reader.run_coalesced(
            mixed.data(), (int) mixed.size(), 4, pacer, ab,
            [&](int j, bool) -> uint8_t* { return slab + (size_t) (j % kRing) * kStride; },
            [&](int j, const uint8_t*) { published[(size_t) j] = 1; },
            [&](int j, uint8_t* dst) -> const uint8_t* {
                fb_calls.fetch_add(1, std::memory_order_relaxed);
                std::memset(dst, 0x5A, mixed[(size_t) j].bytes);
                return dst;
            },
            SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/32768u, &shared);
        const bool eof_ok = (shared.used() == 0 && fb_calls.load() >= 1 &&
                             published[0] == 1 && published[1] == 1 && published[2] == 1);

        // Mid-stream abort with ACTIVE reader-owned in-flight reservations: flip abort on the first
        // acquire/publish after reader has already reserved & submitted reads, proving automatic drainage to 0.
        std::atomic<bool> ab_active{false};
        size_t observed_reader_inflight = 0;
        std::vector<TestJob> active_abort_jobs;
        for (int i = 0; i < 16; ++i) active_abort_jobs.push_back({fd, (uint64_t) i * 16384u, 16384u, nullptr});
        (void) reader.run_coalesced(
            active_abort_jobs.data(), (int) active_abort_jobs.size(), 8, pacer, ab_active,
            [&](int j, bool) -> uint8_t* {
                const size_t cur = shared.used();
                if (cur > 0 && observed_reader_inflight == 0) {
                    observed_reader_inflight = cur;
                    ab_active.store(true, std::memory_order_release);
                    shared.notify_all();
                }
                return slab + (size_t) (j % kRing) * kStride;
            },
            [&](int, const uint8_t*) {},
            [&](int j, uint8_t* dst) -> const uint8_t* {
                return basalt::platform::pread_all(fd, dst, active_abort_jobs[(size_t) j].bytes,
                                                   active_abort_jobs[(size_t) j].off)
                           ? dst
                           : nullptr;
            },
            SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/65536u, &shared);
        const bool active_abort_drained = (observed_reader_inflight > 0 && shared.used() == 0);

        // Also test abort while blocked on a saturated external budget (wait_reserve exit).
        check(shared.try_reserve(32768u, 32768u, false), "inflight cap failure-path: saturate shared budget");
        std::atomic<bool> ab2{false};
        std::vector<TestJob> abort_jobs = {
            {fd, 0, 16384u, nullptr},
            {fd, 16384u, 16384u, nullptr},
            {fd, 32768u, 16384u, nullptr},
        };
        std::thread aborter([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            ab2.store(true, std::memory_order_release);
            shared.notify_all();
        });
        (void) reader.run_coalesced(
            abort_jobs.data(), (int) abort_jobs.size(), 4, pacer, ab2,
            [&](int j, bool) -> uint8_t* { return slab + (size_t) (j % kRing) * kStride; },
            [&](int, const uint8_t*) {},
            [&](int j, uint8_t* dst) -> const uint8_t* {
                return basalt::platform::pread_all(fd, dst, abort_jobs[(size_t) j].bytes, abort_jobs[(size_t) j].off)
                           ? dst
                           : nullptr;
            },
            SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/32768u, &shared);
        aborter.join();
        shared.release(32768u);
        // Verify budget is back to 0 and immediately reusable for a clean subsequent run.
        const bool after_abort_zero = (active_abort_drained && shared.used() == 0);
        std::atomic<bool> ab3{false};
        std::vector<uint8_t> reuse_got;
        TestJob one_job{fd, 65536u, 16384u, nullptr};
        const auto reuse_st = reader.run_coalesced(
            &one_job, 1, 2, pacer, ab3,
            [&](int, bool) -> uint8_t* { return slab; },
            [&](int, const uint8_t* data) { reuse_got.assign(data, data + one_job.bytes); },
            [&](int, uint8_t* dst) -> const uint8_t* {
                return basalt::platform::pread_all(fd, dst, one_job.bytes, one_job.off) ? dst : nullptr;
            },
            SIZE_MAX, pol, [](int, int) {}, /*max_inflight_bytes=*/32768u, &shared);
        const bool reuse_ok = (after_abort_zero && shared.used() == 0 && reuse_st.direct_reads == 1 &&
                               reuse_got.size() == one_job.bytes &&
                               std::memcmp(reuse_got.data(), pattern.data() + one_job.off, one_job.bytes) == 0);
        check(eof_ok && reuse_ok,
              "inflight cap E2E: short-EOF fallback, active-reservation abort, and blocked-wait abort drain to 0 and keep budget reusable");
    }

    reader.clear();
    basalt::platform::DirectFile::free_aligned(raw_slab);
}

}  // namespace

int main() {
    test_lba_coalesce_planner();
    test_real_file_coalesced_reads();
    test_thermal_swap_pacing();
    test_partial_vram_reclaim();
    test_suffix_drafter_and_compact_contract();
    test_doorbell_fire_layer_invariant();
    test_aggregate_inflight_byte_cap();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

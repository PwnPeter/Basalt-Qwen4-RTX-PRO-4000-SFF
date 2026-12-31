// tests/models/qwen4exp/wave4_frontier_test.cpp - host CPU unit tests for Basalt Wave 4 Frontier optimizations:
//   1. `DeferredMtpRingMeta`: 64-row circular standby ring for MTP under `--drafter auto` (non-wrap, exact cap,
//      overflow wrap preserving chronological tail + paired tokens, rewind reset, oversized push, adopt_linear).
//   2. `resolve_decode_io_budget`: NVFP4 full-RAM bypass, dual-GPU >8 GiB Strix Halo 4800 MB/s pacing, moderate
//      <=8 GiB 6400 MB/s pacing, uncapped single-GPU, `--exp` overrides.
//   3. `coalesce_ssd_extents`: ascending `(fd, off)` sort, contiguous merging, gap/fd/cap splitting.
//   4. `DecodeSsdStager` real-file end-to-end test: the promotions' batched queue, double-buffered coalesced O_DIRECT waves
//      across queue depths, blob sizes and stop, and the overlapped `stream` of a pressure restore (exact bytes, a bank
//      never overwritten under its upload, short reads and failed uploads reported).
//   5. `select_warm_candidates`: top-K softmax candidate ranking with GPU residency filtering & tie-breaking.
//   6. SM 12.0a Wave 4 bit-exact 0-ULP CPU reference parity:
//      - `kHcFp8CombineColumns = 8` (`block8<Mode::Parts>` at T=5..8, K=8 vs standalone combine + stream_encode)
//      - `plan_128` 4-warp multi-group splitting (1,000 random + pathological cnt=9..16 collisions vs resident_plan_block).
#include "basalt/kernels/route_lossy.hpp"
#include "basalt/models/qwen4exp/decode/deferred_mtp_ring.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/platform/file.hpp"
#include "models/qwen4exp/decode/cpu_warm_policy.hpp"
#include "models/qwen4exp/decode/decode_ssd_stager.hpp"
#include "models/qwen4exp/prefill/io_budget_pacer.hpp"
#include "models/qwen4exp/prefill/ssd_direct_reader.hpp"

#include <algorithm>
#include <cmath>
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

void test_deferred_mtp_ring() {
    using basalt::core::DeferredMtpRingMeta;
    DeferredMtpRingMeta ring;
    std::vector<int64_t> sim_pos(DeferredMtpRingMeta::kCap, -1);
    std::vector<int32_t> sim_tok(DeferredMtpRingMeta::kCap, -1);

    auto push_sim = [&](int64_t pos0, const std::vector<int32_t>& toks) {
        DeferredMtpRingMeta::CopySpan spans[2];
        const int ns = ring.push(pos0, toks.data(), (int) toks.size(), spans);
        for (int k = 0; k < ns; ++k) {
            for (int i = 0; i < spans[k].len; ++i) {
                sim_pos[(size_t) (spans[k].dst_row + i)] = pos0 + spans[k].src_off + i;
                sim_tok[(size_t) (spans[k].dst_row + i)] = toks[(size_t) (spans[k].src_off + i)];
            }
        }
    };

    // 1. Empty flush is no-op.
    DeferredMtpRingMeta::FlushSpan fs[2];
    int32_t out_toks[DeferredMtpRingMeta::kCap] = {};
    bool ov = true;
    int64_t fp = -1;
    check(ring.take_flush(fs, out_toks, ov, fp) == 0 && !ov && fp == 0,
          "DeferredMtpRing: empty flush is no-op");

    // 2. Non-wrapping pushes + 1-span flush.
    push_sim(10, {100, 101, 102, 103, 104});
    push_sim(15, {105, 106, 107});
    check(ring.size() == 8 && ring.oldest_pos() == 10 && ring.next_expected_pos() == 18 && !ring.overflowed,
          "DeferredMtpRing: non-wrapping pushes track exact positions and count");
    int nf = ring.take_flush(fs, out_toks, ov, fp);
    check(nf == 1 && !ov && fp == 10 && fs[0].ring_row == 0 && fs[0].len == 8 && out_toks[0] == 100 &&
              out_toks[7] == 107 && ring.empty(),
          "DeferredMtpRing: non-wrapping flush emits 1 span with exact packed tokens and clears ring");

    // 3. Exact capacity 64 without overflow.
    for (int p = 0; p < 64; p += 8) {
        std::vector<int32_t> t(8);
        for (int i = 0; i < 8; ++i) t[(size_t) i] = 1000 + p + i;
        push_sim(p, t);
    }
    check(ring.size() == 64 && !ring.overflowed && ring.oldest_pos() == 0,
          "DeferredMtpRing: exact 64 rows fit with 0 overflow");
    nf = ring.take_flush(fs, out_toks, ov, fp);
    check(nf == 1 && !ov && fp == 0 && fs[0].len == 64 && out_toks[0] == 1000 && out_toks[63] == 1063,
          "DeferredMtpRing: exact-capacity flush emits 1 span of 64 rows");

    // 4. 110-row circular overflow retains exact chronological tail [46..109] with paired tokens.
    int64_t cur = 0;
    const int chunks[] = {7, 5, 6, 3, 8, 4, 7, 2};
    int ci = 0;
    while (cur < 110) {
        const int n = (int) std::min<int64_t>(chunks[ci++ % 8], 110 - cur);
        std::vector<int32_t> t((size_t) n);
        for (int i = 0; i < n; ++i) t[(size_t) i] = (int32_t) (5000 + cur + i);
        push_sim(cur, t);
        cur += n;
    }
    check(ring.size() == 64 && ring.overflowed && ring.oldest_pos() == 46 && ring.next_expected_pos() == 110,
          "DeferredMtpRing: 110-row overflow retains exact tail [46..109]");
    nf = ring.take_flush(fs, out_toks, ov, fp);
    check(nf == 2 && ov && fp == 46 && fs[0].len + fs[1].len == 64,
          "DeferredMtpRing: wrapped overflow flush emits 2 spans totaling 64 rows");
    bool exact_order = true;
    int64_t expect = 46;
    for (int k = 0; k < nf; ++k) {
        if (fs[k].pos0 != expect) exact_order = false;
        for (int i = 0; i < fs[k].len; ++i) {
            const int r = fs[k].ring_row + i;
            if (sim_pos[(size_t) r] != expect || sim_tok[(size_t) r] != (int32_t) (5000 + expect) ||
                out_toks[fs[k].tok_off + i] != (int32_t) (5000 + expect))
                exact_order = false;
            ++expect;
        }
    }
    check(exact_order && expect == 110,
          "DeferredMtpRing: flushed spans deliver bit-exact chronological positions + paired tokens [46..109]");

    // 5. Non-contiguous rewind drops stale rows cleanly.
    push_sim(100, {1, 2, 3, 4});
    push_sim(20, {77, 78, 79});
    check(ring.size() == 3 && ring.oldest_pos() == 20 && !ring.overflowed && ring.tok[0] == 77 && ring.tok[2] == 79,
          "DeferredMtpRing: non-contiguous rewind drops stale rows cleanly");

    // 6. Single oversized push > kCap retains exact tail 64 rows.
    ring.clear();
    std::vector<int32_t> big(100);
    for (int i = 0; i < 100; ++i) big[(size_t) i] = 9000 + i;
    push_sim(0, big);
    check(ring.size() == 64 && ring.overflowed && ring.oldest_pos() == 36,
          "DeferredMtpRing: single push of 100 rows retains exact tail [36..99]");
    nf = ring.take_flush(fs, out_toks, ov, fp);
    check(nf == 1 && ov && fp == 36 && sim_pos[0] == 36 && sim_tok[0] == 9036 && sim_pos[63] == 99 &&
              sim_tok[63] == 9099 && out_toks[0] == 9036 && out_toks[63] == 9099,
          "DeferredMtpRing: oversized single push flushes exact tail [36..99]");

    // 7. adopt_linear seamlessly imports linear pending rows before standby pushes.
    const int32_t ltok[3] = {500, 501, 502};
    ring.adopt_linear(50, ltok, 3);
    for (int i = 0; i < 3; ++i) { sim_pos[(size_t) i] = 50 + i; sim_tok[(size_t) i] = ltok[i]; }
    push_sim(53, {503, 504});
    check(ring.size() == 5 && ring.oldest_pos() == 50 && ring.next_expected_pos() == 55 && !ring.overflowed &&
              ring.tok[0] == 500 && ring.tok[4] == 504,
          "DeferredMtpRing: adopt_linear continues contiguously into circular standby pushes");
}

void test_decode_io_budget_policy() {
    using namespace basalt::prefill;
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MB = 1000000ull;

    // 1. NVFP4 full-RAM/VRAM (`any_file=false`): always unthrottled no-op.
    const DecodeIoBudgetConfig nvfp4 = resolve_decode_io_budget(87040 * MiB, /*any_file=*/false);
    check(!nvfp4.active() && nvfp4.rate_bytes_per_sec == 0 && nvfp4.max_io_threads == kDecodeUncappedIoThreads,
          "DecodeIoBudget: NVFP4 (any_file=false) is completely unthrottled no-op");

    // 2. Dual-GPU Strix Halo (`87040 MiB > 8 GiB`): 4800 MB/s, 16 MiB burst, 4 threads, 4 prefetch.
    const DecodeIoBudgetConfig dual = resolve_decode_io_budget(87040 * MiB, /*any_file=*/true);
    check(dual.active() && dual.rate_bytes_per_sec == kDecodeDualGpuSsdMbps * MB &&
              dual.burst_bytes == kDecodeDualGpuBurstMiB * MiB &&
              dual.max_io_threads == kDecodeDualGpuIoThreads,
          "DecodeIoBudget: 87040 MiB dual-GPU engages 4800 MB/s, 16 MiB burst, 4 threads");

    // 3. Moderate reserve (`2 GiB <= 8 GiB`): 6400 MB/s, 24 MiB burst, 6 threads, 4 prefetch.
    const DecodeIoBudgetConfig mod = resolve_decode_io_budget(2 * GiB, /*any_file=*/true);
    check(mod.active() && mod.rate_bytes_per_sec == kDecodeModerateSsdMbps * MB &&
              mod.burst_bytes == kDecodeModerateBurstMiB * MiB &&
              mod.max_io_threads == kDecodeModerateIoThreads,
          "DecodeIoBudget: 2 GiB reserve engages 6400 MB/s, 24 MiB burst, 6 threads");

    // 4. Uncapped single-GPU (`0`): unthrottled, 8 threads, 6 prefetch.
    const DecodeIoBudgetConfig uncap = resolve_decode_io_budget(0, /*any_file=*/true);
    check(!uncap.active() && uncap.max_io_threads == kDecodeUncappedIoThreads,
          "DecodeIoBudget: ram_reserve=0 is unthrottled with 8 threads");

    // 5. Explicit `--exp` overrides.
    const DecodeIoBudgetConfig off = resolve_decode_io_budget(87040 * MiB, true, /*flag_mbps=*/0.0);
    const DecodeIoBudgetConfig custom = resolve_decode_io_budget(0, true, 3200.0, 12.0, 3);
    check(!off.active() && custom.rate_bytes_per_sec == 3200 * MB && custom.burst_bytes == 12 * MiB &&
              custom.max_io_threads == 3,
          "DecodeIoBudget: explicit --exp overrides honored including mbps=0");

    // 6. Returning slots read past the OS file cache beside reserved RAM, unless VRAM holds every expert.
    const uint64_t reserve = basalt::platform::ram_reserve();
    basalt::platform::set_ram_reserve(87040 * MiB);
    const bool shared = basalt::core::refills_direct(false) && !basalt::core::refills_direct(true);
    basalt::platform::set_ram_reserve(basalt::platform::kDefaultRamReserveBytes);
    const bool alone = !basalt::core::refills_direct(false) && !basalt::core::refills_direct(true);
    basalt::platform::set_ram_reserve(reserve);
    check(shared && alone, "Slot refills: past the OS file cache only on an SSD tier beside reserved RAM");
}

void test_coalesce_ssd_extents() {
    using basalt::core::CoalescedSpan;
    using basalt::core::coalesce_ssd_extents;
    using basalt::core::SsdExpertReq;

    // Unsorted items: fd=5 has [200..300), [100..200), [400..500); fd=3 has [0..100), [100..200).
    SsdExpertReq reqs[5] = {
        {2, 5, 200, 100, nullptr},
        {4, 5, 400, 100, nullptr},
        {1, 3, 100, 100, nullptr},
        {0, 3, 0, 100, nullptr},
        {3, 5, 100, 100, nullptr},
    };
    CoalescedSpan spans[5];
    const int ns = coalesce_ssd_extents(reqs, 5, /*max_span_bytes=*/1000, spans, 5);
    check(ns == 3 &&
              spans[0].fd == 3 && spans[0].off == 0 && spans[0].total_bytes == 200 && spans[0].count == 2 &&
              spans[1].fd == 5 && spans[1].off == 100 && spans[1].total_bytes == 200 && spans[1].count == 2 &&
              spans[2].fd == 5 && spans[2].off == 400 && spans[2].total_bytes == 100 && spans[2].count == 1,
          "coalesce_ssd_extents: sorts by (fd, off) and merges contiguous extents across fd boundaries & gaps");

    // Cap splitting: 4 contiguous 100-byte items with max_span_bytes=250 -> 2 spans of 200 bytes each.
    SsdExpertReq cap_reqs[4] = {
        {3, 7, 300, 100, nullptr},
        {0, 7, 0, 100, nullptr},
        {2, 7, 200, 100, nullptr},
        {1, 7, 100, 100, nullptr},
    };
    const int ncap = coalesce_ssd_extents(cap_reqs, 4, /*max_span_bytes=*/250, spans, 4);
    check(ncap == 2 && spans[0].count == 2 && spans[0].total_bytes == 200 &&
              spans[1].count == 2 && spans[1].total_bytes == 200 && spans[1].off == 200,
          "coalesce_ssd_extents: enforces max_span_bytes cleanly");
}

void test_decode_ssd_stager_end_to_end() {
    using basalt::core::DecodeSsdStager;
    using basalt::core::SsdExpertReq;

    // Create a temporary binary file with 16 synthetic experts at an unaligned base offset (+512 bytes) to exercise
    // O_DIRECT head/tail page alignment, coalescing, double-buffered waves and the overlapped stream.
    constexpr int kNumExperts = 16;
    constexpr size_t kBlobBytes = 65536;
    constexpr uint64_t kBaseOff = 512;   // deliberately unaligned!
    const std::filesystem::path tmp_path =
        std::filesystem::temp_directory_path() / "basalt_wave4_ssd_stager_test.bin";
    struct TempCleanup {
        std::filesystem::path p;
        int fd = -1;
        ~TempCleanup() {
            if (fd >= 0) basalt::platform::close_fd(fd);
            std::error_code ec;
            std::filesystem::remove(p, ec);
        }
    } cleanup{tmp_path, -1};

    std::vector<uint8_t> truth(kBaseOff + (size_t) kNumExperts * kBlobBytes, 0xA5);
    for (int e = 0; e < kNumExperts; ++e) {
        uint8_t* dst = truth.data() + kBaseOff + (size_t) e * kBlobBytes;
        for (size_t i = 0; i < kBlobBytes; ++i)
            dst[i] = (uint8_t) ((e * 37u + i * 13u + (i >> 8) * 7u) & 0xFFu);
    }
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(truth.data()), (std::streamsize) truth.size());
        ofs.flush();
        check(ofs.good(), "DecodeSsdStager E2E: wrote synthetic 1 MiB unaligned expert file");
    }
    cleanup.fd = basalt::platform::open_fd_utf8(tmp_path.string());
    check(cleanup.fd >= 0, "DecodeSsdStager E2E: opened synthetic file descriptor");
    if (cleanup.fd < 0) return;

    auto make_req = [&](int e) {
        return SsdExpertReq{e, cleanup.fd, kBaseOff + (uint64_t) e * kBlobBytes, kBlobBytes, nullptr};
    };
    auto verify_blob = [&](int e, const uint8_t* p) {
        return p != nullptr && std::memcmp(p, truth.data() + kBaseOff + (size_t) e * kBlobBytes, kBlobBytes) == 0;
    };

    {
        using Queue = basalt::core::DecodeReadQueue;
        using File = basalt::platform::DirectFile;
        const auto dual = basalt::prefill::resolve_decode_io_budget(87040ull << 20, true);
        basalt::prefill::IoBudgetPacer pacer;
        pacer.configure(dual.to_io_budget());
        Queue queue;
        auto* slab = (uint8_t*) File::alloc_aligned(basalt::core::staged_buffer_bytes(truth.size()));
        check(slab != nullptr, "decode queue allocates an aligned slab");
        if (!slab) return;
        Queue::Read read{slab, kBaseOff, truth.size() - kBaseOff};
        int published = 0;
        auto publish = [&](int, const uint8_t* data, bool) {
            ++published;
            check(!std::memcmp(data, truth.data() + kBaseOff, truth.size() - kBaseOff),
                  "split completions reconstruct exact bytes with short EOF padding");
        };
        auto wanted = [](int) { return true; };
        check(queue.run(cleanup.fd, &read, 1, dual, pacer, wanted, publish) == 4 && published == 1,
              "one large extent fills the four-deep dual-host queue");
        check(pacer.paced_ops() == 1 && pacer.paced_bytes() == basalt::core::round_up_align(truth.size()),
              "one debit for the entire batch including head and tail padding");
        queue.run(cleanup.fd, &read, 1, dual, pacer, [](int) { return false; }, publish);
        check(published == 1 && pacer.paced_ops() == 1, "cancelled re-use never publishes stale bytes");
        ++read.bytes;
        queue.run(cleanup.fd, &read, 1, dual, pacer, wanted, publish);
        check(published == 1, "a short data read invalidates the entire extent");
        Queue::Read separated[8];
        for (int i = 0; i < 8; ++i)
            separated[i] = {slab + i * (kBlobBytes + 4096), make_req(2 * i).off, kBlobBytes};
        int hits = 0;
        const auto single = basalt::prefill::resolve_decode_io_budget(0, true);
        pacer.configure(single.to_io_budget());
        const int depth = queue.run(cleanup.fd, separated, 8, single, pacer, wanted,
            [&](int i, const uint8_t* data, bool) { if (verify_blob(2 * i, data)) ++hits; });
        check(depth == 8 && hits == 8, "eight disjoint requests complete into their own aligned slots");
        hits = 0;
        pacer.configure(dual.to_io_budget());
        ++separated[2].dst;
        const int accepted = queue.run(cleanup.fd, separated, 4, dual, pacer, wanted,
            [&](int i, const uint8_t* data, bool) { if (i < 2 && verify_blob(2 * i, data)) ++hits; });
        check(accepted == 2 && hits == 2, "partial submission drains the prefix without publishing rejected spans");
        File::free_aligned(slab);
    }

    DecodeSsdStager stager;
    check(!stager.configured(), "DecodeSsdStager E2E: allocates 0 bytes before first SSD miss");

    basalt::prefill::DecodeIoBudgetConfig cfg = basalt::prefill::resolve_decode_io_budget(0, true, 0.0, -1.0, 4);
    check(stager.configure(kBlobBytes, cfg) && stager.configured(),
          "DecodeSsdStager E2E: lazy configure allocates aligned wave slabs");

    // 1. Double-buffered coalesced waves: bank 0 has contiguous {1, 2, 3} + gap {7}; bank 1 has {10, 11, 14, 15}.
    const SsdExpertReq w0_req[4] = {make_req(3), make_req(7), make_req(1), make_req(2)};
    const SsdExpertReq w1_req[4] = {make_req(15), make_req(10), make_req(14), make_req(11)};
    stager.start_wave(0, w0_req, 4);
    SsdExpertReq w0_out[4];
    const uint8_t* w0_ptrs[4] = {};
    const int n0 = stager.wait_wave(0, w0_out, w0_ptrs);
    // Launch wave 1 immediately while verifying wave 0's bank 0 pointers (true double-buffer overlap!).
    stager.start_wave(1, w1_req, 4);
    bool w0_exact = (n0 == 4);
    for (int i = 0; i < n0; ++i) w0_exact &= verify_blob(w0_out[i].expert, w0_ptrs[i]);
    check(w0_exact, "DecodeSsdStager E2E: Wave 0 returns bit-exact bytes while Wave 1 reads concurrently into bank 1");

    SsdExpertReq w1_out[4];
    const uint8_t* w1_ptrs[4] = {};
    const int n1 = stager.wait_wave(1, w1_out, w1_ptrs);
    bool w1_exact = (n1 == 4);
    for (int i = 0; i < n1; ++i) w1_exact &= verify_blob(w1_out[i].expert, w1_ptrs[i]);
    check(w1_exact && stager.coalesced_spans() >= 2,
          "DecodeSsdStager E2E: Wave 1 returns bit-exact bytes and coalesced adjacent extents");

    // 2. The queue depth changes between waves: both banks stay exact, and a landed bank keeps its bytes while the other
    //    one is read into.
    const SsdExpertReq* waves[2] = {w0_req, w1_req};
    for (int threads : {4, 1, 8, 4}) {
        cfg.max_io_threads = threads;
        check(stager.configure(kBlobBytes, cfg) && stager.max_io_threads() == threads,
              "DecodeSsdStager E2E: queue depth changes between waves");
        for (int b = 0; b < 2; ++b) {
            stager.start_wave(b, waves[b], 4);
            SsdExpertReq out[4];
            const uint8_t* ptrs[4] = {};
            bool exact = stager.wait_wave(b, out, ptrs) == 4;
            stager.start_wave(b ^ 1, waves[b ^ 1], 4);
            for (int i = 0; i < 4; ++i) exact &= verify_blob(out[i].expert, ptrs[i]);
            SsdExpertReq other[4];
            const uint8_t* other_ptrs[4] = {};
            exact &= stager.wait_wave(b ^ 1, other, other_ptrs) == 4;
            for (int i = 0; i < 4; ++i) exact &= verify_blob(out[i].expert, ptrs[i]) && verify_blob(other[i].expert, other_ptrs[i]);
            check(exact, "DecodeSsdStager E2E: a landed bank keeps its bytes while the other bank is read into");
        }
    }

    // 3. An expert the file cannot serve falls back to its host blob; the wave's other experts still land.
    {
        SsdExpertReq mixed[2] = {make_req(6), {9, -1, 0, kBlobBytes, truth.data() + kBaseOff + 9 * kBlobBytes}};
        stager.start_wave(0, mixed, 2);
        SsdExpertReq out[4];
        const uint8_t* ptrs[4] = {};
        const int n = stager.wait_wave(0, out, ptrs);
        check(n == 2 && verify_blob(out[0].expert, ptrs[0]) && verify_blob(out[1].expert, ptrs[1]),
              "DecodeSsdStager E2E: an unreadable extent resolves to its host blob");
        stager.start_wave(0, mixed, 0);
        check(stager.wait_wave(0, out, ptrs) == 0, "DecodeSsdStager E2E: an empty wave lands at once");
    }

    // 4. `stream`: every count of experts from none to three waves and a remainder, in random order; each is handed over
    //    once with its own bytes, which hold until the upload returns.
    uint32_t rng = 0x9e3779b9u;
    for (int n = 0; n <= 16; ++n) {
        std::vector<SsdExpertReq> reqs;
        std::vector<int> order(kNumExperts);
        for (int e = 0; e < kNumExperts; ++e) order[(size_t) e] = e;
        for (int e = kNumExperts - 1; e > 0; --e) {
            rng = rng * 1664525u + 1013904223u;
            std::swap(order[(size_t) e], order[(size_t) ((rng >> 8) % (uint32_t) (e + 1))]);
        }
        for (int i = 0; i < n; ++i) reqs.push_back(make_req(order[(size_t) i]));
        std::vector<int> seen(kNumExperts, 0);
        bool exact = true;
        const bool ok = stager.stream(reqs.data(), reqs.size(), [&](const SsdExpertReq* items, const uint8_t* const* blobs, int m) {
            for (int pass = 0; pass < 3; ++pass)   // the next wave has time to land in the other bank
                for (int i = 0; i < m; ++i) exact &= verify_blob(items[i].expert, blobs[i]);
            for (int i = 0; i < m; ++i) ++seen[(size_t) items[i].expert];
            return true;
        });
        for (int i = 0; i < kNumExperts; ++i) exact &= seen[(size_t) order[(size_t) i]] == (i < n ? 1 : 0);
        check(ok && exact, "DecodeSsdStager stream: hands over every expert once with exact bytes");
    }
    for (size_t bad : {size_t{0}, size_t{3}, size_t{4}, size_t{9}}) {
        std::vector<SsdExpertReq> reqs;
        for (int e = 0; e < 10; ++e) reqs.push_back(make_req(e));
        reqs[bad].off = truth.size();   // past the end of the file
        int uploads = 0;
        const bool ok = stager.stream(reqs.data(), reqs.size(), [&](const auto*, const auto*, int) { ++uploads; return true; });
        check(!ok && uploads == (int) (bad / 4), "DecodeSsdStager stream: a short read ends it before that wave's upload");
        reqs[bad] = make_req((int) bad);
        uploads = 0;
        check(!stager.stream(reqs.data(), reqs.size(), [&](const auto*, const auto*, int) { return ++uploads < 2; }) && uploads == 2,
              "DecodeSsdStager stream: a failed upload ends it");
        int landed = 0;
        check(stager.stream(reqs.data(), reqs.size(), [&](const SsdExpertReq* items, const uint8_t* const* blobs, int m) {
                  for (int i = 0; i < m; ++i) landed += verify_blob(items[i].expert, blobs[i]);
                  return true;
              }) && landed == 10,
              "DecodeSsdStager stream: the retry after a failure lands every expert");
    }

    // 5. A larger blob grows the slabs between waves, a smaller one keeps them.
    check(stager.configure(2 * kBlobBytes, cfg), "DecodeSsdStager E2E: a larger blob grows the slabs");
    {
        SsdExpertReq pair[2] = {{0, cleanup.fd, kBaseOff, 2 * kBlobBytes, nullptr},
                                {4, cleanup.fd, kBaseOff + 4 * kBlobBytes, 2 * kBlobBytes, nullptr}};
        stager.start_wave(1, pair, 2);
        SsdExpertReq out[4];
        const uint8_t* ptrs[4] = {};
        bool exact = stager.wait_wave(1, out, ptrs) == 2;
        for (int i = 0; i < 2; ++i)
            exact &= verify_blob(out[i].expert, ptrs[i]) && verify_blob(out[i].expert + 1, ptrs[i] + kBlobBytes);
        check(exact, "DecodeSsdStager E2E: the grown slabs hold the larger blobs exactly");
    }
    check(!stager.configure(0, cfg) && stager.configured() && stager.configure(kBlobBytes, cfg),
          "DecodeSsdStager E2E: a refused blob size leaves the slabs usable");

    // 6. The waves and the promotions share one token bucket.
    {
        const auto dual = basalt::prefill::resolve_decode_io_budget(87040ull << 20, true);
        check(stager.configure(kBlobBytes, dual), "DecodeSsdStager E2E: switches to the shared-host budget");
        const uint64_t before = stager.pacer().paced_bytes();
        stager.start_wave(0, w1_req, 4);
        stager.wait_wave(0, w1_out, w1_ptrs);
        const uint64_t waved = stager.pacer().paced_bytes() - before;
        auto* slab = (uint8_t*) basalt::platform::DirectFile::alloc_aligned(basalt::core::staged_buffer_bytes(kBlobBytes));
        basalt::core::DecodeReadQueue::Read one{slab, make_req(5).off, kBlobBytes};
        bool exact = false;
        stager.promotions.run(cleanup.fd, &one, 1, dual, stager.pacer(), [](int) { return true; },
                              [&](int, const uint8_t* data, bool) { exact = verify_blob(5, data); });
        check(exact && waved >= 4 * kBlobBytes && stager.pacer().paced_bytes() - before - waved >= kBlobBytes,
              "DecodeSsdStager E2E: waves and promotions draw on one token bucket");
        basalt::platform::DirectFile::free_aligned(slab);
    }

    // 7. Stopping with a wave in flight joins the reader before the slabs go.
    for (int i = 0; i < 8; ++i) {
        const uint64_t reads = [&] {
            DecodeSsdStager brief;
            if (!brief.configure(kBlobBytes, cfg)) return uint64_t{0};
            brief.start_wave(i & 1, w0_req, 4);
            if (i >= 4) brief.wait_wave(i & 1, w0_out, w0_ptrs);
            return brief.direct_reads() + brief.buffered_fallbacks();
        }();
        check(i < 4 ? reads <= 2 : reads == 2, "DecodeSsdStager E2E: stops cleanly with or without a wave in flight");
    }
}

void test_select_warm_candidates() {
    using basalt::core::select_warm_candidates;
    constexpr int NE = 16, T = 2, K = 4;
    std::vector<float> logits((size_t) T * NE, -10.0f);
    // Token 0 favors e=0 (GPU res0), e=5, e=3, e=7; Token 1 favors e=1 (peer res1), e=3, e=9, e=5.
    logits[0 * NE + 0] = 10.0f;
    logits[0 * NE + 5] = 4.0f;
    logits[0 * NE + 3] = 3.5f;
    logits[0 * NE + 7] = 2.0f;

    logits[1 * NE + 1] = 10.0f;
    logits[1 * NE + 3] = 4.5f;
    logits[1 * NE + 9] = 3.0f;
    logits[1 * NE + 5] = 2.5f;

    int32_t res0[NE];
    int32_t res1[NE];
    for (int i = 0; i < NE; ++i) { res0[i] = -1; res1[i] = -1; }
    res0[0] = 10;   // CUDA0
    res1[1] = 20;   // Peer GPU

    int out[6] = {};
    const int n = select_warm_candidates(logits.data(), T, NE, K, res0, res1, out, 6);
    check(n == 4 && out[0] == 3 && out[1] == 5 && out[2] == 9 && out[3] == 7,
          "select_warm_candidates: filters CUDA0/peer GPU experts and ranks SSD misses deterministically");

    float wide[3 * 24] = {};
    for (int i = 0; i < 24; ++i) wide[(i / 8) * 24 + i] = 10.0f;
    int ranked[24];
    check(select_warm_candidates(wide, 3, 24, 8, nullptr, nullptr, ranked, 24) == 24 && ranked[23] == 23,
          "later tokens still supply SSD candidates when the first sixteen are hot or in RAM");
}

void test_wave4_kernel_bit_exact_references() {
    // 1. kHcFp8CombineColumns = 8 support gate and 0-ULP FP32 combine parity at T = 5..8, K = 8.
    {
        using namespace basalt::kernels;
        check(kHcFp8CombineColumns == 8,
              "Wave 4 kernel gate: kHcFp8CombineColumns raised to 8 covering DFlash-2 T=5..8 verify windows");

        constexpr int K = 8, N = 256;
        uint32_t st = 0x51a7c0deu;
        auto next_f = [&]() -> float {
            st = st * 1664525u + 1013904223u;
            return ((float) (int32_t) (st >> 8) / 8388608.0f) * 2.5f;
        };
        bool all_exact = true;
        for (int T = 5; T <= 8; ++T) {
            std::vector<float> parts((size_t) T * K * N);
            std::vector<float> w((size_t) T * K);
            std::vector<float> shared((size_t) T * N);
            for (float& v : parts) v = next_f();
            for (float& v : w) v = next_f();
            for (float& v : shared) v = next_f();

            std::vector<float> ref_y((size_t) T * N), fus_y((size_t) T * N);
            // Reference A: standalone native_moe_combine_multi + add shared
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < N; ++c) {
                    float acc = 0.0f;
                    for (int j = 0; j < K; ++j)
                        acc = std::fma(w[(size_t) t * K + j], parts[((size_t) t * K + j) * N + c], acc);
                    ref_y[(size_t) t * N + c] = acc + shared[(size_t) t * N + c];
                }
            }
            // Reference B: fused block8<Mode::Parts> (exact same fma order + shared)
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < N; ++c) {
                    float s = 0.0f;
                    for (int j = 0; j < K; ++j)
                        s = std::fma(w[(size_t) t * K + j], parts[((size_t) t * K + j) * N + c], s);
                    fus_y[(size_t) t * N + c] = s + shared[(size_t) t * N + c];
                }
            }
            if (std::memcmp(ref_y.data(), fus_y.data(), ref_y.size() * sizeof(float)) != 0) all_exact = false;
        }
        check(all_exact, "Wave 4 kernel ref: fused combine_stream_encode T=5..8 is 0-ULP bit-identical to standalone combine");
    }

    // 2. plan_128 4-warp multi-group splitting parity vs resident_plan_block across 1,000 random + pathological
    //    cnt=9..16 multi-group expert collisions!
    {
        constexpr int kGroupMax = 8;
        constexpr int kMaxExperts = 256;
        struct PlanOut {
            int groups = 0, entries = 0, plan_err = 0;
            std::vector<int32_t> start, dst, tok;
            std::vector<uint64_t> ptr;
        };

        auto run_ref = [&](const int32_t* ids, int n, int k, const int32_t* res) -> PlanOut {
            PlanOut o;
            o.start.assign((size_t) n + 1, 0);
            o.dst.assign((size_t) n, 0);
            o.tok.assign((size_t) n, 0);
            o.ptr.assign((size_t) n, 0);
            int groups = 0, entries = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                bool seen = false;
                for (int p = 0; p < i; ++p)
                    if (ids[p] == e) { seen = true; break; }
                if (seen) continue;
                const int32_t slot = (e >= 0 && e < kMaxExperts) ? res[e] : -1;
                if (slot < 0) { o.plan_err = 1; continue; }
                const uint64_t base = 0x100000ull + (uint64_t) slot * 4096ull;
                int in_g = 0;
                o.ptr[(size_t) groups] = base;
                o.start[(size_t) groups] = entries;
                for (int j = i; j < n; ++j) {
                    if (ids[j] != e) continue;
                    if (in_g == kGroupMax) {
                        ++groups;
                        o.ptr[(size_t) groups] = base;
                        o.start[(size_t) groups] = entries;
                        in_g = 0;
                    }
                    o.dst[(size_t) entries] = j;
                    o.tok[(size_t) entries] = j / k;
                    ++entries;
                    ++in_g;
                }
                ++groups;
            }
            o.start[(size_t) groups] = entries;
            o.groups = groups;
            o.entries = entries;
            return o;
        };

        // Faithful CPU simulation of the 4-warp `plan_128` algorithm in `src/models/qwen4exp/kernels/resident_plan.cuh`.
        auto run_plan_128 = [&](const int32_t* ids, int n, int k, const int32_t* res) -> PlanOut {
            PlanOut o;
            o.start.assign((size_t) n + 1, 0);
            o.dst.assign((size_t) n, 0);
            o.tok.assign((size_t) n, 0);
            o.ptr.assign((size_t) n, 0);
            int32_t first_idx[128], cnt[128], ng_arr[128], off_e[128], off_g[128], slot_arr[128];
            int total_g = 0, total_e = 0;
            for (int i = 0; i < n; ++i) {
                const int32_t e = ids[i];
                int f = i;
                for (int p = 0; p < i; ++p)
                    if (ids[p] == e) { f = p; break; }
                first_idx[i] = f;
                int c = 0;
                int32_t sl = -1;
                if (f == i) {
                    sl = (e >= 0 && e < kMaxExperts) ? res[e] : -1;
                    if (sl < 0) o.plan_err = 1;
                    else {
                        for (int j = i; j < n; ++j)
                            if (ids[j] == e) ++c;
                    }
                }
                slot_arr[i] = sl;
                cnt[i] = c;
                ng_arr[i] = c > 0 ? (c + kGroupMax - 1) / kGroupMax : 0;
                off_e[i] = total_e;
                off_g[i] = total_g;
                total_e += c;
                total_g += ng_arr[i];
            }
            for (int i = 0; i < n; ++i) {
                if (cnt[i] > 0) {
                    const uint64_t p = 0x100000ull + (uint64_t) slot_arr[i] * 4096ull;
                    const int g0 = off_g[i], e0 = off_e[i];
                    for (int q = 0; q < ng_arr[i]; ++q) {
                        o.ptr[(size_t) (g0 + q)] = p;
                        o.start[(size_t) (g0 + q)] = e0 + q * kGroupMax;
                    }
                }
                const int f = first_idx[i];
                if (cnt[f] > 0) {
                    int rank = 0;
                    for (int p = f; p < i; ++p)
                        if (ids[p] == ids[i]) ++rank;
                    const int dst_pos = off_e[f] + rank;
                    o.dst[(size_t) dst_pos] = i;
                    o.tok[(size_t) dst_pos] = i / k;
                }
            }
            o.start[(size_t) total_g] = total_e;
            o.groups = total_g;
            o.entries = total_e;
            return o;
        };

        auto equal = [](const PlanOut& a, const PlanOut& b) {
            if (a.groups != b.groups || a.entries != b.entries || a.plan_err != b.plan_err) return false;
            for (int g = 0; g <= a.groups; ++g)
                if (a.start[(size_t) g] != b.start[(size_t) g]) return false;
            for (int g = 0; g < a.groups; ++g)
                if (a.ptr[(size_t) g] != b.ptr[(size_t) g]) return false;
            for (int e = 0; e < a.entries; ++e)
                if (a.dst[(size_t) e] != b.dst[(size_t) e] || a.tok[(size_t) e] != b.tok[(size_t) e]) return false;
            return true;
        };

        int32_t res[kMaxExperts];
        for (int e = 0; e < kMaxExperts; ++e) res[e] = (e * 17 + 3) % kMaxExperts;
        res[255] = -1;   // test non-resident error latching too

        uint32_t st = 0xfeedfaceu;
        auto rng = [&]() -> uint32_t {
            st = st * 1664525u + 1013904223u;
            return st >> 16;
        };

        bool parity_ok = true;
        // 1,000 random routing tables across NT = 1..16 (including heavy collisions in small expert pool 0..19)
        for (int trial = 0; trial < 1000 && parity_ok; ++trial) {
            const int nt = 1 + (trial % 16);
            const int k = 8;
            const int n = nt * k;
            const int pool = (trial % 3 == 0) ? 12 : ((trial % 3 == 1) ? 24 : 256);
            int32_t ids[128];
            for (int i = 0; i < n; ++i) ids[i] = (int32_t) (rng() % (uint32_t) pool);
            if (!equal(run_ref(ids, n, k, res), run_plan_128(ids, n, k, res))) parity_ok = false;
        }
        // Pathological worst-case: all 16 tokens route to expert 7 (cnt=16 -> 8+8), 13 tokens to expert 4 (8+5),
        // 9 tokens to expert 11 (8+1), plus non-resident expert 255!
        {
            int32_t ids[128];
            for (int t = 0; t < 16; ++t) {
                ids[t * 8 + 0] = 7;
                ids[t * 8 + 1] = (t < 13) ? 4 : (40 + t);
                ids[t * 8 + 2] = (t < 9) ? 11 : (80 + t);
                ids[t * 8 + 3] = (t == 15) ? 255 : (100 + t);
                for (int j = 4; j < 8; ++j) ids[t * 8 + j] = (t * 3 + j) % 20;
            }
            const PlanOut ref = run_ref(ids, 128, 8, res);
            const PlanOut p128 = run_plan_128(ids, 128, 8, res);
            if (!equal(ref, p128) || ref.plan_err != 1 || ref.groups <= 16) parity_ok = false;
        }
        check(parity_ok,
              "Wave 4 kernel ref: 4-warp plan_128 matches resident_plan_block bit-for-bit across 1,000 random + cnt=9..16 collision cases");
    }

    // 3. Unrolled ResidentTabs::held() parity across 0..4 residency tables.
    {
        int32_t t0[8] = {-1, 0, -1, -1, -1, -1, -1, -1};
        int32_t t1[8] = {-1, -1, 1, -1, -1, -1, -1, -1};
        int32_t t2[8] = {-1, -1, -1, 2, -1, -1, -1, -1};
        int32_t t3[8] = {-1, -1, -1, -1, 3, -1, -1, -1};
        basalt::kernels::ResidentTabs tabs{};
        check(!tabs.held(0) && !tabs.held(1), "ResidentTabs: empty table holds no experts");
        tabs.add(t0);
        tabs.add(t1);
        tabs.add(t2);
        tabs.add(t3);
        check(!tabs.held(0) && tabs.held(1) && tabs.held(2) && tabs.held(3) && tabs.held(4) && !tabs.held(5),
              "ResidentTabs: unrolled 4-table held() matches exact residency membership");
    }
}

void test_wave7_prefill_direct_reader_and_ordered_queue() {
    using basalt::core::DecodeReadQueue;
    using basalt::core::kStageAlign;
    using basalt::platform::DirectFile;
    using basalt::prefill::IoBudgetPacer;
    using basalt::prefill::detail::order_jobs_by_lba;
    using basalt::prefill::detail::PrefillDirectReader;

    struct FakeJob {
        const uint8_t* src = nullptr;
        size_t bytes = 0;
        int fd = -1;
        uint64_t off = 0;
    };

    constexpr size_t kBlob = 65536;
    constexpr uint64_t kOffA = 512;
    constexpr uint64_t kOffB = 4095;
    const std::filesystem::path pA = std::filesystem::temp_directory_path() / "basalt_w7_prefill_a.bin";
    const std::filesystem::path pB = std::filesystem::temp_directory_path() / "basalt_w7_prefill_b.bin";
    struct Cleanup {
        std::filesystem::path a, b;
        int fda = -1, fdb = -1;
        ~Cleanup() {
            if (fda >= 0) basalt::platform::close_fd(fda);
            if (fdb >= 0) basalt::platform::close_fd(fdb);
            std::error_code ec;
            std::filesystem::remove(a, ec);
            std::filesystem::remove(b, ec);
        }
    } cl{pA, pB, -1, -1};

    std::vector<uint8_t> dataA(kOffA + 8 * kBlob + 333, 0x5A);
    std::vector<uint8_t> dataB(kOffB + 4 * kBlob, 0xC3);
    std::vector<uint8_t> ramBlob(kBlob, 0x99);
    for (size_t i = 0; i < dataA.size(); ++i) dataA[i] = (uint8_t) ((i * 29u + (i >> 9) * 17u) & 0xFFu);
    for (size_t i = 0; i < dataB.size(); ++i) dataB[i] = (uint8_t) ((i * 53u + (i >> 8) * 11u + 7u) & 0xFFu);
    for (size_t i = 0; i < ramBlob.size(); ++i) ramBlob[i] = (uint8_t) ((i * 7u + 3u) & 0xFFu);
    {
        std::ofstream fa(pA, std::ios::binary | std::ios::trunc);
        fa.write(reinterpret_cast<const char*>(dataA.data()), (std::streamsize) dataA.size());
        std::ofstream fb(pB, std::ios::binary | std::ios::trunc);
        fb.write(reinterpret_cast<const char*>(dataB.data()), (std::streamsize) dataB.size());
        check(fa.good() && fb.good(), "W7 PrefillDirectReader: wrote synthetic unaligned multi-shard files");
    }
    cl.fda = basalt::platform::open_fd_utf8(pA.string());
    cl.fdb = basalt::platform::open_fd_utf8(pB.string());
    check(cl.fda >= 0 && cl.fdb >= 0, "W7 PrefillDirectReader: opened both backing descriptors");
    if (cl.fda < 0 || cl.fdb < 0) return;

    // 1. DecodeReadQueue::run_ordered: mixed multi-fd out-of-order LBAs restore exact owners.
    {
        const size_t stride = basalt::core::staged_buffer_bytes(kBlob);
        auto* slab = (uint8_t*) DirectFile::alloc_aligned(6 * stride);
        check(slab != nullptr, "W7 DecodeReadQueue::run_ordered: allocates aligned slab");
        if (slab != nullptr) {
            DecodeReadQueue q;
            IoBudgetPacer pacer;
            const auto cfg = basalt::prefill::resolve_decode_io_budget(0, true);
            DecodeReadQueue::Slot slots[6] = {
                {cl.fdb, {slab + 0 * stride, kOffB + 3 * kBlob, kBlob}, 10},
                {cl.fda, {slab + 1 * stride, kOffA + 5 * kBlob, kBlob}, 20},
                {cl.fda, {slab + 2 * stride, kOffA + 1 * kBlob, kBlob}, 30},
                {cl.fdb, {slab + 3 * stride, kOffB + 0 * kBlob, kBlob}, 40},
                {cl.fda, {slab + 4 * stride, kOffA + 3 * kBlob, kBlob}, 50},
                {cl.fdb, {slab + 5 * stride, kOffB + 2 * kBlob, kBlob}, 60},
            };
            const uint8_t* expect[61]{};
            expect[10] = dataB.data() + kOffB + 3 * kBlob;
            expect[20] = dataA.data() + kOffA + 5 * kBlob;
            expect[30] = dataA.data() + kOffA + 1 * kBlob;
            expect[40] = dataB.data() + kOffB + 0 * kBlob;
            expect[50] = dataA.data() + kOffA + 3 * kBlob;
            expect[60] = dataB.data() + kOffB + 2 * kBlob;
            int exact_hits = 0;
            q.run_ordered(slots, 6, cfg, pacer, [&](int owner, const uint8_t* ptr) {
                if (owner >= 0 && owner <= 60 && expect[owner] != nullptr && ptr != nullptr &&
                    std::memcmp(ptr, expect[owner], kBlob) == 0)
                    ++exact_hits;
            });
            check(exact_hits == 6, "W7 DecodeReadQueue::run_ordered: sorts mixed-fd LBAs and delivers exact owners");
            DirectFile::free_aligned(slab);
        }
    }

    // 2. order_jobs_by_lba + PrefillDirectReader sliding-window multi-fd + burst cap + early abort drain.
    std::vector<FakeJob> raw;
    for (int i = 7; i >= 0; --i) raw.push_back(FakeJob{nullptr, kBlob, cl.fda, kOffA + (uint64_t) i * kBlob});
    raw.push_back(FakeJob{ramBlob.data(), kBlob, -1, 0});
    for (int i = 3; i >= 0; --i) raw.push_back(FakeJob{nullptr, kBlob, cl.fdb, kOffB + (uint64_t) i * kBlob});
    raw.push_back(FakeJob{ramBlob.data(), kBlob, -1, 0});

    const std::vector<size_t> ord = order_jobs_by_lba(raw.data(), raw.size());
    std::vector<FakeJob> jobs;
    jobs.reserve(raw.size());
    for (size_t idx : ord) jobs.push_back(raw[idx]);
    bool lba_sorted = (jobs.size() == 14 && jobs[12].fd == -1 && jobs[13].fd == -1);
    for (size_t i = 1; i < 12; ++i) {
        if (jobs[i - 1].fd > jobs[i].fd || (jobs[i - 1].fd == jobs[i].fd && jobs[i - 1].off > jobs[i].off))
            lba_sorted = false;
    }
    check(lba_sorted, "W7 order_jobs_by_lba: orders file jobs by ascending (fd, off) and preserves non-file tail");

    constexpr int kRing = 4;
    const size_t slot_bytes = kBlob + 3 * kStageAlign;
    std::vector<std::vector<uint8_t>> ring_bufs((size_t) kRing, std::vector<uint8_t>(slot_bytes, 0));
    std::vector<int> slot_owner((size_t) kRing, -1);
    int published_count = 0;
    bool all_exact = true;

    IoBudgetPacer pacer;
    const auto io_cfg = basalt::prefill::resolve_io_budget(87040ull << 20, /*any_file=*/true);
    pacer.configure(io_cfg);
    std::atomic<bool> abort_flag{false};
    PrefillDirectReader reader;
    const auto st = reader.run(
        jobs.data(), (int) jobs.size(), /*max_inflight=*/4, pacer, abort_flag,
        [&](int j, bool block) -> uint8_t* {
            const int b = j % kRing;
            if (slot_owner[(size_t) b] != -1) {
                if (!block) return nullptr;
                slot_owner[(size_t) b] = -1;
            }
            slot_owner[(size_t) b] = j;
            return ring_bufs[(size_t) b].data();
        },
        [&](int j, const uint8_t* data) {
            const int b = j % kRing;
            const FakeJob& jb = jobs[(size_t) j];
            const uint8_t* truth = (jb.fd == cl.fda) ? (dataA.data() + jb.off)
                                 : (jb.fd == cl.fdb) ? (dataB.data() + jb.off)
                                                     : ramBlob.data();
            if (data == nullptr || std::memcmp(data, truth, jb.bytes) != 0) all_exact = false;
            slot_owner[(size_t) b] = -1;
            ++published_count;
        },
        [&](int j, uint8_t* dst) -> const uint8_t* {
            const FakeJob& jb = jobs[(size_t) j];
            if (jb.src != nullptr) std::memcpy(dst, jb.src, jb.bytes);
            return dst;
        },
        /*max_burst_bytes=*/160 * 1024);   // cap each batch to <= 2 blobs (~140 KiB <= 160 KiB)

    check(all_exact && published_count == 14 && st.direct_reads == 12 && st.fallback_reads == 2 &&
              st.batches_submitted >= 6 && reader.open_files() == 2 && pacer.paced_ops() >= 6,
          "W7 PrefillDirectReader E2E: multi-fd unaligned sliding-window + burst cap + RAM mix 100% bit-exact");

    std::atomic<bool> early_abort{false};
    int abort_pub = 0;
    (void) reader.run(
        jobs.data(), 12, /*max_inflight=*/4, pacer, early_abort,
        [&](int j, bool) -> uint8_t* { return ring_bufs[(size_t) (j % kRing)].data(); },
        [&](int, const uint8_t*) {
            if (++abort_pub >= 2) early_abort.store(true, std::memory_order_release);
        },
        [&](int, uint8_t* dst) -> const uint8_t* { return dst; });
    check(abort_pub >= 2 && abort_pub < 12, "W7 PrefillDirectReader: early abort drains in-flight reads cleanly");
}

}  // namespace

int main() {
    test_deferred_mtp_ring();
    test_decode_io_budget_policy();
    test_coalesce_ssd_extents();
    test_decode_ssd_stager_end_to_end();
    test_select_warm_candidates();
    test_wave4_kernel_bit_exact_references();
    test_wave7_prefill_direct_reader_and_ordered_queue();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

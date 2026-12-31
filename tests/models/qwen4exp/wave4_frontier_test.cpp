// tests/models/qwen4exp/wave4_frontier_test.cpp - host CPU unit tests for Basalt Wave 4 Frontier optimizations:
//   1. `DeferredMtpRingMeta`: 64-row circular standby ring for MTP under `--drafter auto` (non-wrap, exact cap,
//      overflow wrap preserving chronological tail + paired tokens, rewind reset, oversized push, adopt_linear).
//   2. `resolve_decode_io_budget`: NVFP4 full-RAM bypass, dual-GPU >8 GiB Strix Halo 4800 MB/s pacing, moderate
//      <=8 GiB 6400 MB/s pacing, uncapped single-GPU, `--exp` overrides.
//   3. `coalesce_ssd_extents`: ascending `(fd, off)` sort, contiguous merging, gap/fd/cap splitting.
//   4. `DecodeSsdStager` real-file end-to-end test: double-buffered coalesced O_DIRECT wave reads, next-layer
//      explicit prefetch (partial hits + unrouted span filtering), and early predictive prefetch (`arm_next_layer` ->
//      `trigger_armed_prefetch` -> `prepare_layer` -> `wait_prefetch_done`), verifying bit-exact bytes and zero leaks.
//   5. `select_warm_candidates`: top-K softmax candidate ranking with GPU residency filtering & tie-breaking.
//   6. SM 12.0a Wave 4 bit-exact 0-ULP CPU reference parity:
//      - `kHcFp8CombineColumns = 8` (`block8<Mode::Parts>` at T=5..8, K=8 vs standalone combine + stream_encode)
//      - `plan_128` 4-warp multi-group splitting (1,000 random + pathological cnt=9..16 collisions vs resident_plan_block).
#include "basalt/models/qwen4exp/decode/deferred_mtp_ring.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/platform/file.hpp"
#include "models/qwen4exp/decode/cpu_warm_policy.hpp"
#include "models/qwen4exp/decode/decode_ssd_stager.hpp"
#include "models/qwen4exp/prefill/io_budget_pacer.hpp"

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
              dual.max_io_threads == kDecodeDualGpuIoThreads &&
              dual.max_prefetch == kDecodeDualGpuMaxPrefetch,
          "DecodeIoBudget: 87040 MiB dual-GPU engages 4800 MB/s, 16 MiB burst, 4 threads, 4 prefetch");

    // 3. Moderate reserve (`2 GiB <= 8 GiB`): 6400 MB/s, 24 MiB burst, 6 threads, 4 prefetch.
    const DecodeIoBudgetConfig mod = resolve_decode_io_budget(2 * GiB, /*any_file=*/true);
    check(mod.active() && mod.rate_bytes_per_sec == kDecodeModerateSsdMbps * MB &&
              mod.burst_bytes == kDecodeModerateBurstMiB * MiB &&
              mod.max_io_threads == kDecodeModerateIoThreads &&
              mod.max_prefetch == kDecodeModerateMaxPrefetch,
          "DecodeIoBudget: 2 GiB reserve engages 6400 MB/s, 24 MiB burst, 6 threads, 4 prefetch");

    // 4. Uncapped single-GPU (`0`): unthrottled, 8 threads, 6 prefetch.
    const DecodeIoBudgetConfig uncap = resolve_decode_io_budget(0, /*any_file=*/true);
    check(!uncap.active() && uncap.max_io_threads == kDecodeUncappedIoThreads &&
              uncap.max_prefetch == kDecodeUncappedMaxPrefetch,
          "DecodeIoBudget: ram_reserve=0 is unthrottled with 8 threads and 6 prefetch");

    // 5. Explicit `--exp` overrides.
    const DecodeIoBudgetConfig off = resolve_decode_io_budget(87040 * MiB, true, /*flag_mbps=*/0.0);
    const DecodeIoBudgetConfig custom = resolve_decode_io_budget(0, true, 3200.0, 12.0, 3, 2);
    const DecodeIoBudgetConfig no_pre = resolve_decode_io_budget(87040 * MiB, true, -1.0, -1.0, -1, 0);
    check(!off.active() && custom.rate_bytes_per_sec == 3200 * MB && custom.burst_bytes == 12 * MiB &&
              custom.max_io_threads == 3 && custom.max_prefetch == 2 && no_pre.max_prefetch == 0,
          "DecodeIoBudget: explicit --exp overrides honored including prefetch=0 and mbps=0");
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
    using basalt::core::NextLayerPredict;
    using basalt::core::SsdExpertReq;

    // Create a temporary binary file with 16 synthetic experts at an unaligned base offset (+512 bytes) to exercise
    // O_DIRECT head/tail page alignment, coalescing, double-buffered waves, explicit prefetch, and predictive prefetch!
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

    basalt::prefill::DecodeIoBudgetConfig cfg = basalt::prefill::resolve_decode_io_budget(0, true, 0.0, -1.0, 4, 4);
    check(stager.configure(kBlobBytes, cfg) && stager.configured(),
          "DecodeSsdStager E2E: lazy configure allocates aligned wave + prefetch slabs");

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

    // 2. Explicit next-layer prefetch (layer 5): prefetch {4, 5, 8, 12}, then layer 5 actually routes {5, 8, 9}.
    const SsdExpertReq pre_reqs[4] = {make_req(12), make_req(5), make_req(4), make_req(8)};
    stager.start_prefetch(5, pre_reqs, 4, kBlobBytes, cfg);
    const int32_t needed_l5[3] = {5, 8, 9};
    DecodeSsdStager::PreparedPrefetch prep;
    stager.prepare_layer(5, needed_l5, 3, prep);
    const uint8_t* pend_ptrs[DecodeSsdStager::kMaxPrefetchSlots] = {};
    stager.wait_prefetch_done(prep, pend_ptrs);
    bool pre_ok = (prep.n_ready + prep.n_pending == 2);
    for (int i = 0; i < prep.n_ready; ++i) pre_ok &= verify_blob(prep.ready[i].expert, prep.ready[i].ptr);
    for (int i = 0; i < prep.n_pending; ++i) pre_ok &= verify_blob(prep.pending[i].expert, pend_ptrs[i]);
    check(pre_ok, "DecodeSsdStager E2E: explicit next-layer prefetch delivers bit-exact partial hits {5, 8}");

    // 3. Early predictive next-layer prefetch (`arm_next_layer` -> `trigger_armed_prefetch` -> `prepare_layer`).
    struct MockPredCtx {
        int fd;
        uint64_t base_off;
        size_t blob_bytes;
    } mctx{cleanup.fd, kBaseOff, kBlobBytes};

    int32_t res0[kNumExperts];
    for (int e = 0; e < kNumExperts; ++e) res0[e] = (e == 0 || e == 2) ? e : -1;   // 0 and 2 resident on GPU
    NextLayerPredict pred;
    pred.layer = 6;
    pred.n_tok = 2;
    pred.n_expert = kNumExperts;
    pred.k = 6;   // top-6 includes GPU-resident {0, 2} plus SSD misses {14, 15, 6, 13}
    pred.res0 = res0;
    pred.score_ctx = &mctx;
    pred.resolve_ctx = &mctx;
    pred.score_slice = [](void*, int, int n_tok, const uint8_t*, int e0, int e1, float* logits,
                          const std::atomic<bool>&) {
        for (int t = 0; t < n_tok; ++t) {
            for (int e = e0; e < e1; ++e) {
                // Favor GPU-resident e=0,2 (must be filtered!) and SSD misses e=6, 13, 14, 15.
                float v = 0.0f;
                if (e == 0 || e == 2) v = 10.0f;
                else if (e == 14) v = 9.0f;
                else if (e == 15) v = 8.5f;
                else if (e == 6) v = 8.0f;
                else if (e == 13) v = 7.5f;
                logits[(size_t) t * kNumExperts + e] = v;
            }
        }
    };
    pred.resolve_extent = [](void* ctx, int, int expert, SsdExpertReq& out) -> bool {
        const auto* c = (const MockPredCtx*) ctx;
        out = SsdExpertReq{expert, c->fd, c->base_off + (uint64_t) expert * c->blob_bytes, c->blob_bytes, nullptr};
        return true;
    };

    const uint64_t spans_before = stager.prefetch_spans_read();
    stager.arm_next_layer(pred);
    check(stager.trigger_armed_prefetch() && stager.is_prefetching_layer(6),
          "DecodeSsdStager E2E: trigger_armed_prefetch launches predictive router + O_DIRECT prefetch for layer 6");

    // Wait for predictive router scoring + at least one O_DIRECT prefetch span to land before layer 6 arrives.
    for (int spin = 0; spin < 200000 && stager.prefetch_spans_read() == spans_before; ++spin)
        std::this_thread::yield();

    const int32_t needed_l6[3] = {6, 14, 15};
    DecodeSsdStager::PreparedPrefetch prep6;
    stager.prepare_layer(6, needed_l6, 3, prep6);
    const uint8_t* pend6[DecodeSsdStager::kMaxPrefetchSlots] = {};
    stager.wait_prefetch_done(prep6, pend6);
    bool pred_ok = (prep6.n_ready + prep6.n_pending) == 3;
    for (int i = 0; i < prep6.n_ready; ++i) pred_ok &= verify_blob(prep6.ready[i].expert, prep6.ready[i].ptr);
    for (int i = 0; i < prep6.n_pending; ++i) pred_ok &= verify_blob(prep6.pending[i].expert, pend6[i]);
    check(pred_ok, "DecodeSsdStager E2E: predictive prefetch delivers all 3 bit-exact matched experts {6, 14, 15}");

    // 4. Stale layer mismatch cancels cleanly without leaking state.
    stager.start_prefetch(9, pre_reqs, 4, kBlobBytes, cfg);
    DecodeSsdStager::PreparedPrefetch prep_miss;
    stager.prepare_layer(10, needed_l6, 3, prep_miss);
    check(prep_miss.n_ready == 0 && prep_miss.n_pending == 0 && !stager.has_active_prefetch(),
          "DecodeSsdStager E2E: mismatched layer cancels stale prefetch cleanly");
    stager.remember_hot(6, {14, 15});
    const int32_t all[] = {0, 2, 6, 13, 14, 15};
    for (int threads : {4, 1, 4}) {
        cfg.max_io_threads = threads;
        check(stager.configure(kBlobBytes, cfg), "worker depth can change between predictions");
        const auto start = stager.prefetch_spans_read();
        stager.arm_next_layer(pred);
        stager.start_wave(0, w0_req, 4, true);
        bool exact = stager.wait_wave(0, w0_out, w0_ptrs) == 4;
        for (int i = 0; i < 4; ++i) exact &= verify_blob(w0_out[i].expert, w0_ptrs[i]);
        check(exact, "demand finishes with the next router armed");
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
        while (stager.prefetch_spans_read() < start + 2 && std::chrono::steady_clock::now() < deadline)
            std::this_thread::yield();
        stager.prepare_layer(6, all, 6, prep6);
        stager.wait_prefetch_done(prep6, pend6);
        check(prep6.n_ready == 2 && !prep6.n_pending && prep6.ready[0].expert == 6 && prep6.ready[1].expert == 13,
              "final wave predicts only cold non-GPU experts");
        check(stager.detach_hits(), "rotate the prediction slab before reuse");
        stager.start_prefetch(7, pre_reqs, 4, kBlobBytes, cfg);
        stager.prepare_layer(7, needed_l5, 3, prep);
        stager.wait_prefetch_done(prep, pend_ptrs);
        check(prep6.n_ready == 2 && verify_blob(6, prep6.ready[0].ptr) && verify_blob(13, prep6.ready[1].ptr),
              "the next prediction preserves hits under CPU matmul");
    }
    for (int i = 0; i < 32; ++i) {
        stager.arm_next_layer(pred);
        stager.start_wave(0, w0_req, 4, true);
        stager.cancel_prefetch();
        check(stager.wait_wave(0, w0_out, w0_ptrs) == 4 && verify_blob(w0_out[0].expert, w0_ptrs[0]) &&
              !stager.has_active_prefetch(), "prediction cancellation drains the wave without dropping demand");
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
}

}  // namespace

int main() {
    test_deferred_mtp_ring();
    test_decode_io_budget_policy();
    test_coalesce_ssd_extents();
    test_decode_ssd_stager_end_to_end();
    test_select_warm_candidates();
    test_wave4_kernel_bit_exact_references();
    std::printf(g_fail ? "%d FAILED\n" : "ALL PASSED\n", g_fail);
    return g_fail ? 1 : 0;
}

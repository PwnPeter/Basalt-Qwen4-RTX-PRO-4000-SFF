// tests/models/qwen4exp/drafter_arbiter_test.cpp - comprehensive host CPU unit tests for the Zero-Tax 3-Gate
// Adaptive Multi-Regime Lossless `dmtp / DFlash-2 <-> MTP` Arbiter (`--drafter auto`):
//   1. `tokenizer/vocab.json` think-tag extraction (`<think>`/`</think>`, `[THINK]`/`[/THINK]`)
//   2. Gate 2: decoupled greedy-safe `ThinkTagTracker` (prompt seeding, single-token + multi-token sequences)
//   3. Gate 1: `ConcurrencyArbiter` (`C >= 4` forced MTP, `C >= 2 && ctx >= 32K` forced MTP for 2x75K,
//      short `C = 2..3` independent Block-first EWMA probe/lock/re-probe/rollback)
//   4. Gate 3: `SlotArbiter` bidirectional rolling EWMA `kept / round_ms` (`alpha=0.18`, `kMinDwell=8`,
//      `kSwitchMargin=1.05`, `kProbeEvery=32`, prose->MTP, code->Block, anti-oscillation hysteresis & rollback)
//   5. Deterministic `--reproducible` fallback (zero wall-clock jitter dependence)
//   6. Zero-tax 256-row `DeferredTapRingMeta` circular ring sync (wrap, overflow gap tracking, rewind reset)
//   7. Full end-to-end multi-regime conversation lifecycle
//   8. Plain DFlash-2 packs: solo moves by yield and by the pooled `RateLead`, at any context length
#include "models/qwen4exp/serve/drafter_arbiter.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using basalt::core::DeferredTapRingMeta;
using basalt::models::qwen4exp::serve::ConcurrencyArbiter;
using basalt::models::qwen4exp::serve::DrafterCaps;
using basalt::models::qwen4exp::serve::DrafterKind;
using basalt::models::qwen4exp::serve::file_block_rows;
using basalt::models::qwen4exp::serve::is_block_drafter;
using basalt::models::qwen4exp::serve::parse_think_tags_from_vocab_json;
using basalt::models::qwen4exp::serve::RateLead;
using basalt::models::qwen4exp::serve::SlotArbiter;
using basalt::models::qwen4exp::serve::ThinkTagConfig;
using basalt::models::qwen4exp::serve::ThinkTagTracker;

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

void test_vocab_json_parsing() {
    ThinkTagConfig cfg;
    const std::string json =
        "{\"hello\": 1, \"\\\"quoted\\\"\": 2, \"\\u0120world\": 3, "
        "\"<think>\": 151667, \"</think>\": 151668, \"[THINK]\": 151670, \"[/THINK]\": 151671, \"oob\": 300000}";
    check(parse_think_tags_from_vocab_json(json, 250000, cfg), "vocab.json parser succeeds on realistic JSON");
    check(cfg.open_id == 151667 && cfg.close_id == 151668, "vocab.json extracts <think> and </think>");
    check(cfg.alt_open_id == 151670 && cfg.alt_close_id == 151671, "vocab.json extracts [THINK] and [/THINK]");
    check(cfg.any(), "ThinkTagConfig::any() true when tags present");

    ThinkTagConfig oob_cfg;
    check(parse_think_tags_from_vocab_json("{\"<think>\": 200000, \"</think>\": 50}", 1000, oob_cfg),
          "vocab.json succeeds while ignoring OOB IDs");
    check(oob_cfg.open_id == -1 && oob_cfg.close_id == 50, "vocab.json filters token IDs >= n_vocab");

    ThinkTagConfig empty_cfg;
    check(parse_think_tags_from_vocab_json("{}", 1000, empty_cfg) && !empty_cfg.any(),
          "vocab.json handles empty JSON object");
    check(!parse_think_tags_from_vocab_json("not json", 1000, empty_cfg), "vocab.json rejects malformed input");
}

void test_gate2_think_tag_tracker() {
    ThinkTagConfig cfg;
    cfg.open_id = 100;
    cfg.close_id = 101;
    cfg.alt_open_id = 200;
    cfg.alt_close_id = 201;

    SlotArbiter arb;
    arb.configure_think(cfg);
    const int32_t prompt_open[] = {1, 2, 3, 100, 42, 43};
    arb.seed_from_prompt(prompt_open, 6);
    check(arb.think.in_think && arb.active == DrafterKind::Mtp,
          "Gate 2: prompt ending with open <think> seeds in_think=true and active=Mtp");
    check(arb.choose(1, false, 1.0) == DrafterKind::Mtp,
          "Gate 2: chooses Mtp while inside <think>");

    const int32_t close_toks[] = {50, 101, 51};
    check(arb.observe_tokens(close_toks, 3), "Gate 2: observing </think> reports state flip");
    check(!arb.think.in_think && arb.active == DrafterKind::Block && arb.dwell == 0,
          "Gate 2: </think> switches immediately to Block and resets dwell");
    check(arb.choose(1, false, 1.0) == DrafterKind::Block,
          "Gate 2: chooses Block immediately after </think>");

    const int32_t prompt_closed[] = {1, 100, 5, 6, 101, 7};
    arb.seed_from_prompt(prompt_closed, 6);
    check(!arb.think.in_think && arb.active == DrafterKind::Block,
          "Gate 2: prompt with closed <think>...</think> starts in Block");

    const int32_t alt_open[] = {200, 10};
    check(arb.observe_tokens(alt_open, 2) && arb.think.in_think && arb.active == DrafterKind::Mtp,
          "Gate 2: [THINK] flips immediately to Mtp");
    const int32_t alt_close[] = {201};
    check(arb.observe_tokens(alt_close, 1) && !arb.think.in_think && arb.active == DrafterKind::Block,
          "Gate 2: [/THINK] flips immediately back to Block");

    ThinkTagTracker seq_tracker;
    const int32_t oseq[] = {10, 11, 12};
    const int32_t cseq[] = {20, 21, 22};
    seq_tracker.configure_seq(oseq, 3, cseq, 3);
    const int32_t stream_open[] = {10, 10, 11, 12};
    check(seq_tracker.observe(stream_open, 4) && seq_tracker.in_think,
          "Gate 2: multi-token open sequence handles overlapping prefix");
    const int32_t stream_close[] = {99, 20, 20, 21, 22, 88};
    check(seq_tracker.observe(stream_close, 6) && !seq_tracker.in_think,
          "Gate 2: multi-token close sequence handles overlapping prefix");
}

void test_gate1_concurrency_arbiter() {
    ConcurrencyArbiter conc;
    SlotArbiter arb;

    // 1. C >= 4 forces MTP unconditionally (live and --reproducible)
    check(conc.choose(4, false) == DrafterKind::Mtp && conc.choose(8, false) == DrafterKind::Mtp,
          "Gate 1: C>=4 unconditionally forces Mtp");
    check(arb.choose(4, false, &conc) == DrafterKind::Mtp && arb.choose(6, true, &conc) == DrafterKind::Mtp,
          "Gate 1: SlotArbiter forces Mtp for C>=4");

    // 2. Long-context concurrent C >= 2 (ctx >= 32K, e.g. 2x75K) forces MTP immediately!
    check(conc.choose(2, false, 75000) == DrafterKind::Mtp && conc.choose(2, true, 32768) == DrafterKind::Mtp,
          "Gate 1: C>=2 with ctx>=32K (2x75K) immediately routes to Mtp");
    check(arb.choose(2, false, &conc, 75000) == DrafterKind::Mtp && arb.choose(2, true, &conc, 32768) == DrafterKind::Mtp,
          "Gate 1: SlotArbiter immediately routes 2x75K C2 to Mtp");

    // 3. Short C == 2 (ctx < 32K): probes Block first (4 rounds), then Mtp (4 rounds), locks winner (+3%)
    for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r) {
        check(conc.choose(2, false, 2048) == DrafterKind::Block, "Gate 1 short C2: initial probe runs Block");
        conc.observe(2, DrafterKind::Block, 8, 20.0, false, 2048);   // 0.40 tok/ms
    }
    for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r) {
        check(conc.choose(2, false, 2048) == DrafterKind::Mtp, "Gate 1 short C2: second probe runs Mtp");
        conc.observe(2, DrafterKind::Mtp, 6, 20.0, false, 2048);     // 0.30 tok/ms
    }
    check(conc.choose(2, false, 2048) == DrafterKind::Block,
          "Gate 1 short C2: locks Block when Block leads (0.40 vs 0.30)");

    // 4. Short C == 3 is independent of C == 2: let Mtp win at C == 3
    for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r) {
        check(conc.choose(3, false, 2048) == DrafterKind::Block, "Gate 1 short C3: initial probe runs Block");
        conc.observe(3, DrafterKind::Block, 6, 30.0, false, 2048);   // 0.20 tok/ms
    }
    for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r) {
        check(conc.choose(3, false, 2048) == DrafterKind::Mtp, "Gate 1 short C3: second probe runs Mtp");
        conc.observe(3, DrafterKind::Mtp, 9, 30.0, false, 2048);     // 0.30 tok/ms
    }
    check(conc.choose(3, false, 2048) == DrafterKind::Mtp && conc.choose(2, false, 2048) == DrafterKind::Block,
          "Gate 1: short C2 and C3 lock independently without cross-contamination");
    check(conc.mtp_vs_block_ratio(3) > 1.4, "Gate 1 C3: mtp_vs_block_ratio reflects measured lead");

    // 5. Periodic re-probe at short C == 2 after 64 rounds: rollback if Mtp fails +3% margin
    for (int r = 0; r < ConcurrencyArbiter::kProbeEvery; ++r) {
        check(conc.choose(2, false, 2048) == DrafterKind::Block, "Gate 1 short C2: stays locked on Block during dwell");
        conc.observe(2, DrafterKind::Block, 8, 20.0, false, 2048);   // 0.40 tok/ms
    }
    check(conc.choose(2, false, 2048) == DrafterKind::Mtp, "Gate 1 short C2: triggers periodic alt probe after 64 rounds");
    for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r)
        conc.observe(2, DrafterKind::Mtp, 7, 20.0, false, 2048);     // 0.35 tok/ms < 0.40 * 1.03 -> rollback
    check(conc.choose(2, false, 2048) == DrafterKind::Block && conc.buckets[0].rollbacks == 1 && conc.buckets[0].switches == 0,
          "Gate 1 short C2: rolls back cleanly when alt fails +3% margin");

    // 6. Second periodic re-probe where Mtp clearly wins (0.55 tok/ms) -> commits switch!
    for (int r = 0; r < ConcurrencyArbiter::kProbeEvery; ++r)
        conc.observe(2, DrafterKind::Block, 8, 20.0, false, 2048);
    check(conc.choose(2, false, 2048) == DrafterKind::Mtp, "Gate 1 short C2: triggers second periodic probe");
    for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r)
        conc.observe(2, DrafterKind::Mtp, 11, 20.0, false, 2048);    // 0.55 tok/ms -> EWMA > 0.412
    check(conc.choose(2, false, 2048) == DrafterKind::Mtp && conc.buckets[0].switches == 1,
          "Gate 1 short C2: switches to Mtp once EWMA clears +3% margin");

    // 7. Outlier glitches (> 2000 ms or 0 ms) and >= 32K observations do not poison short C2 EWMA
    const double before = conc.buckets[0].mtp_tok_ms;
    conc.observe(2, DrafterKind::Mtp, 5, 5000.0, false, 2048);
    conc.observe(2, DrafterKind::Mtp, 5, 0.0, false, 2048);
    conc.observe(2, DrafterKind::Mtp, 5, 50.0, false, 75000);
    check(conc.buckets[0].mtp_tok_ms == before, "Gate 1: ignores glitches and >=32K observations on short-C2 bucket");

    // 8. --reproducible deterministic routing: short C2/C3 -> Block, long C2 (>=32K) -> Mtp, C>=4 -> Mtp
    check(conc.choose(2, true, 2048) == DrafterKind::Block && conc.choose(2, true, 40000) == DrafterKind::Mtp &&
              conc.choose(4, true, 2048) == DrafterKind::Mtp,
          "Gate 1: --reproducible matches live-silicon deterministic policy");
}

void test_gate3_ewma_hysteresis_and_rollback() {
    // 1. Low-acceptance C1 prose (RTX 60W pattern): Wave 3 fast 4-round prose-to-MTP entry!
    // Block acc drops <= 0.48 at round 4 -> probes Mtp immediately at dwell=4 -> Mtp wins -> switches!
    SlotArbiter arb;
    for (int r = 0; r < SlotArbiter::kFastProseDwell; ++r) {
        check(arb.choose(1, false, 1.0) == DrafterKind::Block, "Gate 3 fast prose: holds Block for kFastProseDwell=4");
        // Prose: 2/7 accepted (~28.6%), Block gets 0.148 tok/ms -> block_acc hits 0.428 <= 0.48 after 4 rounds
        arb.observe_round(DrafterKind::Block, 3, 7, 20.27, false);
    }
    check(arb.choose(1, false, 1.0) == DrafterKind::Mtp && arb.probing && arb.probes == 1,
          "Gate 3 fast prose: clear prose (block_acc<=0.48) triggers Mtp probe at round 4 (fast entry)");
    for (int r = 0; r < SlotArbiter::kProbeLen; ++r) {
        check(arb.choose(1, false, 1.0) == DrafterKind::Mtp, "Gate 3 prose: holds Mtp probe for kProbeLen=4 rounds");
        // Mtp wins prose at 0.165 tok/ms (+11.5% > +5% margin)
        arb.observe_round(DrafterKind::Mtp, 3, 5, 18.18, false);
    }
    check(!arb.probing && arb.active == DrafterKind::Mtp && arb.switches == 1,
          "Gate 3 prose: commits Block -> Mtp switch when Mtp clears +5% margin");

    // 1b. Moderate/borderline prose (acc ~ 0.50 -> block_acc stays > 0.48 at round 4, <= 0.58 at round 8)
    // still respects full kMinDwell=8 before probing!
    {
        SlotArbiter mod;
        for (int r = 0; r < SlotArbiter::kMinDwell; ++r) {
            check(mod.choose(1, false, 1.0) == DrafterKind::Block,
                  "Gate 3 borderline: respects kMinDwell=8 when block_acc stays above 0.48");
            mod.observe_round(DrafterKind::Block, 4, 6, 20.0, false);   // 3/6 = 0.50 -> 0.545 at r4, 0.520 at r8
        }
        check(mod.choose(1, false, 1.0) == DrafterKind::Mtp && mod.probing,
              "Gate 3 borderline: probes Mtp at dwell=8 once block_acc <= 0.58");
    }

    // 2. Anti-thrashing: while staying in steady low-acc prose on Mtp, MUST NOT re-probe every 8 rounds!
    for (int r = 0; r < SlotArbiter::kMinDwell + 8; ++r) {
        check(arb.choose(1, false, 1.0) == DrafterKind::Mtp && !arb.probing,
              "Gate 3 anti-thrash: stays locked on Mtp during steady prose without premature re-probing");
        arb.observe_round(DrafterKind::Mtp, 3, 5, 18.18, false);
    }

    // 3. Sharp regime shift into Code (mtp_acc rises by >= 0.15): triggers Block probe and switches Mtp -> Block!
    bool code_probe_fired = false;
    for (int r = 0; r < 12; ++r) {
        if (arb.choose(1, false, 1.0) == DrafterKind::Block && arb.probing) {
            code_probe_fired = true;
            break;
        }
        arb.observe_round(DrafterKind::Mtp, 6, 5, 22.0, false);   // high-acc code burst
    }
    check(code_probe_fired, "Gate 3 code shift: acceptance jump (>=0.15) triggers Block probe");
    for (int r = 0; r < SlotArbiter::kProbeLen; ++r)
        arb.observe_round(DrafterKind::Block, 7, 7, 23.0, false);   // 0.304 tok/ms (DFlash-2 code dominates!)
    check(!arb.probing && arb.active == DrafterKind::Block && arb.switches == 2,
          "Gate 3 code shift: commits Mtp -> Block switch when DFlash-2 crushes code");

    // 4. Hysteresis rollback: probe whose gain is only +2% (< +5% margin) rolls back cleanly
    SlotArbiter hyst;
    hyst.block_tok_ms = 0.250;
    hyst.mtp_tok_ms = 0.255;   // only +2%, inside +5% hysteresis band (0.2625)
    for (int r = 0; r < SlotArbiter::kProbeEvery; ++r)
        hyst.observe_round(DrafterKind::Block, 5, 7, 20.0, false);   // 0.250 tok/ms
    check(hyst.choose(1, false, 1.0) == DrafterKind::Mtp && hyst.probing,
          "Gate 3 hysteresis: triggers periodic Mtp probe at since_probe==32");
    for (int r = 0; r < SlotArbiter::kProbeLen; ++r)
        hyst.observe_round(DrafterKind::Mtp, 5, 6, 5.0 / 0.255, false);
    check(!hyst.probing && hyst.active == DrafterKind::Block && hyst.rollbacks == 1 && hyst.switches == 0,
          "Gate 3 hysteresis: rolls back cleanly when gain (+2%) is inside +5% band");
}

void test_reproducible_deterministic_mode() {
    ThinkTagConfig cfg;
    cfg.open_id = 100;
    cfg.close_id = 101;

    SlotArbiter a, b;
    a.configure_think(cfg);
    b.configure_think(cfg);

    // Feed 80x different wall-clock latencies (5 ms vs 400 ms) with identical acceptance sequences.
    bool identical = true;
    for (int step = 0; step < 40; ++step) {
        const DrafterKind da = a.choose(1, true, 1.0);
        const DrafterKind db = b.choose(1, true, 1.0);
        if (da != db) identical = false;
        const int kept = (step < 15) ? 2 : 7;   // low-acc prose (1/7 = 0.14 -> Mtp) then high-acc code (6/7 = 0.86 -> Block)
        a.observe_round(da, kept, 7, 5.0, true);
        b.observe_round(db, kept, 7, 400.0, true);
    }
    check(identical, "--reproducible: 100% identical choices despite 80x wall-clock jitter");
    check(a.block_tok_ms == 0.0 && a.mtp_tok_ms == 0.0,
          "--reproducible: never records wall-clock timing into EWMA");
    check(a.switches >= 2 && a.active == DrafterKind::Block,
          "--reproducible: deterministically switches Block -> Mtp (prose <=0.54) -> Block (code >=0.68)");
}

void test_zero_tax_deferred_tap_ring() {
    DeferredTapRingMeta ring;
    std::vector<int64_t> sim_vram(DeferredTapRingMeta::kCap, -1);

    auto push_sim = [&](int64_t pos0, int n) {
        DeferredTapRingMeta::CopySpan spans[2];
        const int ns = ring.push(pos0, n, spans);
        for (int k = 0; k < ns; ++k) {
            for (int i = 0; i < spans[k].len; ++i)
                sim_vram[(size_t) (spans[k].dst_row + i)] = pos0 + spans[k].src_off + i;
        }
    };

    DeferredTapRingMeta::FlushSpan fspans[2];
    bool ov = true;
    int64_t fp = -1;
    check(ring.take_flush(fspans, ov, fp) == 0 && !ov && fp == 0, "DeferredTapRing: empty flush is no-op");

    push_sim(10, 7);
    push_sim(17, 6);
    push_sim(23, 7);
    check(ring.size() == 20 && ring.oldest_pos() == 10 && !ring.overflowed,
          "DeferredTapRing: non-wrapping pushes track exact count and oldest_pos");
    int nf = ring.take_flush(fspans, ov, fp);
    check(nf == 1 && !ov && fp == 10 && fspans[0].ring_row == 0 && fspans[0].len == 20 && fspans[0].pos0 == 10,
          "DeferredTapRing: non-wrapping flush emits 1 exact span");
    check(ring.empty(), "DeferredTapRing: ring cleared after flush");

    for (int p = 0; p < 256; p += 4) push_sim(p, 4);
    check(ring.size() == 256 && !ring.overflowed && ring.oldest_pos() == 0,
          "DeferredTapRing: 256 rows fit without overflow");
    nf = ring.take_flush(fspans, ov, fp);
    check(nf == 1 && !ov && fp == 0 && fspans[0].len == 256, "DeferredTapRing: exact-capacity flush has 0 overflow");

    int64_t cur = 0;
    const int chunks[] = {5, 7, 3, 6, 4, 2, 7, 1};
    int ci = 0;
    while (cur < 310) {
        const int n = (int) std::min<int64_t>(chunks[ci++ % 8], 310 - cur);
        push_sim(cur, n);
        cur += n;
    }
    check(ring.size() == 256 && ring.overflowed && ring.oldest_pos() == 54,
          "DeferredTapRing: 310-row overflow retains exact tail [54..309] and marks overflowed");
    nf = ring.take_flush(fspans, ov, fp);
    check(nf == 2 && ov && fp == 54 && fspans[0].len + fspans[1].len == 256,
          "DeferredTapRing: wrapped overflow flush emits 2 contiguous spans totaling 256 rows");
    bool exact_order = true;
    int64_t expect = 54;
    for (int k = 0; k < nf; ++k) {
        if (fspans[k].pos0 != expect) exact_order = false;
        for (int i = 0; i < fspans[k].len; ++i) {
            if (sim_vram[(size_t) (fspans[k].ring_row + i)] != expect) exact_order = false;
            ++expect;
        }
    }
    check(exact_order && expect == 310,
          "DeferredTapRing: simulated VRAM buffer flush delivers bit-exact chronological positions [54..309]");

    push_sim(100, 5);
    push_sim(105, 4);
    push_sim(20, 3);
    check(ring.size() == 3 && ring.oldest_pos() == 20 && !ring.overflowed,
          "DeferredTapRing: non-contiguous rewind drops stale taps cleanly");

    ring.clear();
    push_sim(0, 300);
    check(ring.size() == 256 && ring.overflowed && ring.oldest_pos() == 44,
          "DeferredTapRing: single push > kCap retains exact tail 256 rows");
    nf = ring.take_flush(fspans, ov, fp);
    check(nf == 1 && ov && fp == 44 && sim_vram[0] == 44 && sim_vram[255] == 299,
          "DeferredTapRing: oversized single push flushes exact tail [44..299]");

    int64_t flushed = 0;
    bool whole = true;
    const auto flush_sim = [&] {
        const int spans = ring.take_flush(fspans, ov, fp);
        whole = whole && !ov;
        for (int k = 0; k < spans; ++k)
            for (int i = 0; i < fspans[k].len; ++i, ++flushed)
                whole = whole && fspans[k].pos0 + i == flushed && sim_vram[(size_t) (fspans[k].ring_row + i)] == flushed;
    };
    for (cur = 0; cur < 3000;) {
        const int n = chunks[ci++ % 8];
        if (ring.spills(cur, n)) flush_sim();
        push_sim(cur, n);
        cur += n;
    }
    flush_sim();
    check(whole && flushed == cur, "DeferredTapRing: flushing before a spill delivers every row once and in order");
    check(!ring.spills(cur, 8), "DeferredTapRing: an empty ring has nothing to spill");
    push_sim(0, 250);
    check(!ring.spills(250, 6) && ring.spills(250, 7) && !ring.spills(40, 7),
          "DeferredTapRing: only rows that continue the ring and no longer fit spill it");
}

void test_end_to_end_regime_lifecycle() {
    ThinkTagConfig cfg;
    cfg.open_id = 151667;
    cfg.close_id = 151668;
    SlotArbiter slot;
    slot.configure_think(cfg);
    ConcurrencyArbiter conc;
    DeferredTapRingMeta tap_ring;
    DeferredTapRingMeta::CopySpan cs[2];

    const int32_t prompt[] = {10, 20, 151667};
    slot.seed_from_prompt(prompt, 3);
    int64_t pos = 3;
    for (int r = 0; r < 10; ++r) {
        check(slot.choose(1, false, &conc, pos) == DrafterKind::Mtp, "Lifecycle P1: stays on Mtp inside <think>");
        const int32_t toks[] = {40, 41, 42, 43};
        slot.observe_tokens(toks, 4);
        slot.observe_round(DrafterKind::Mtp, 4, 5, 16.0, false);
        tap_ring.push(pos, 4, cs);
        pos += 4;
    }
    check(tap_ring.size() == 40 && !tap_ring.overflowed, "Lifecycle P1: 40 taps buffered with 0 block GEMMs");

    const int32_t close_tok[] = {151668, 55};
    check(slot.observe_tokens(close_tok, 2), "Lifecycle P2: </think> detected");
    check(slot.choose(1, false, &conc, pos) == DrafterKind::Block, "Lifecycle P2: immediate switch to Block");
    DeferredTapRingMeta::FlushSpan fs[2];
    bool ov = false;
    int64_t fp = 0;
    const int nf = tap_ring.take_flush(fs, ov, fp);
    check(nf == 1 && !ov && fp == 3 && fs[0].len == 40, "Lifecycle P2: exact 40-row deferred tap flush on MTP->Block");

    // 2x75K long-context concurrent -> Mtp (default dmtp+mtp caps); back to C=1 -> Block!
    check(slot.choose(2, false, &conc, 75000) == DrafterKind::Mtp, "Lifecycle P3: 2x75K C2 overrides to Mtp");
    check(slot.choose(4, false, &conc, pos) == DrafterKind::Mtp, "Lifecycle P3: C=4 overrides to Mtp");
    check(slot.choose(1, false, &conc, pos) == DrafterKind::Block, "Lifecycle P3: C=1 returns seamlessly to Block");
}

void test_wave3_struct_series_lock() {
    ThinkTagConfig cfg;
    cfg.open_id = 151667;
    cfg.close_id = 151668;

    // 1. Wide repeating series T=16/24/32 (suffix lookup: offered==0, window_rows=32, kept=32) locks immediately
    // with ZERO MTP probes across 100 rounds!
    {
        SlotArbiter arb;
        arb.configure_think(cfg);
        arb.observe_round(DrafterKind::Block, 32, 0, 40.0, false, /*window_rows=*/32);
        check(arb.struct_locked && arb.active == DrafterKind::Block && arb.probes == 0,
              "Wave 3 struct lock: T=32 repeating series engages zero-overhead struct_locked immediately");
        for (int r = 0; r < 100; ++r) {
            check(arb.choose(1, false, 1.0) == DrafterKind::Block && !arb.probing,
                  "Wave 3 struct lock: stays locked on Block with 0 periodic MTP probes");
            arb.observe_round(DrafterKind::Block, 24, 0, 32.0, false, /*window_rows=*/24);
        }
        check(arb.probes == 0 && arb.switches == 0 && arb.struct_lock_rounds >= 100,
              "Wave 3 struct lock: 100 repeating-series rounds incur exactly 0 MTP probes and 0 switches");

        // Gate 2 <think> immediately breaks struct_locked -> Mtp; </think> returns to Block unlocked.
        const int32_t open_t[] = {151667};
        check(arb.observe_tokens(open_t, 1) && !arb.struct_locked && arb.active == DrafterKind::Mtp,
              "Wave 3 struct lock: <think> immediately unlocks struct_locked and switches to Mtp");
        check(arb.choose(1, false, 1.0) == DrafterKind::Mtp, "Wave 3 struct lock: chooses Mtp inside <think>");
        const int32_t close_t[] = {151668};
        check(arb.observe_tokens(close_t, 1) && !arb.struct_locked && arb.active == DrafterKind::Block,
              "Wave 3 struct lock: </think> returns cleanly to Block");
    }

    // 2. Normal T<=8 sustained struct (6 rounds at >= 0.86, e.g. 6/7 = 0.857? Use 7/7 = 1.0 and 13/15 = 0.867)
    // locks at round 6 BEFORE kMinDwell=8, incurring ZERO initial MTP probes, and unlocks when acc drops < 0.72!
    {
        SlotArbiter arb;
        for (int r = 0; r < SlotArbiter::kStructLockDwell; ++r) {
            check(arb.choose(1, false, 1.0) == DrafterKind::Block, "Wave 3 struct streak: holds Block");
            arb.observe_round(DrafterKind::Block, 8, 7, 19.0, false, 8);   // 7/7 = 1.00 >= 0.86
        }
        check(arb.struct_locked && arb.probes == 0,
              "Wave 3 struct streak: 6 consecutive high-acc rounds lock BEFORE kMinDwell=8 with 0 probes");
        for (int r = 0; r < 40; ++r) {
            check(arb.choose(1, false, 1.0) == DrafterKind::Block, "Wave 3 struct streak: stays locked across 40 rounds");
            arb.observe_round(DrafterKind::Block, 8, 7, 19.0, false, 8);
        }
        check(arb.probes == 0, "Wave 3 struct streak: 0 MTP probes across 46 sustained struct rounds");

        // Now exit struct into low-acc prose (2/7 = 0.286): unlocks quickly and allows MTP probe!
        bool unlocked = false;
        for (int r = 0; r < 6; ++r) {
            arb.observe_round(DrafterKind::Block, 3, 7, 22.0, false, 8);
            if (!arb.struct_locked) { unlocked = true; break; }
        }
        check(unlocked, "Wave 3 struct unlock: drops out of struct_locked promptly when leaving struct into prose");
    }
}

void test_wave3_3way_long_ctx_and_fast_repro() {
    // 1. 3-way C=2 long-context (2x75K) routing with plain DFlash-2 available (`has_dflash2=true`):
    {
        ConcurrencyArbiter conc;
        conc.configure(DrafterCaps{/*has_dflash2=*/true, /*has_dmtp=*/false, /*has_mtp=*/true});
        SlotArbiter slot;
        slot.configure_caps(conc.caps());

        // Normal 2x75K (!think, acc=0.70 > 0.50): routes to plain DFlash-2 (333.3 tok/s live win!)
        check(conc.choose(2, false, 75000, /*any_think=*/false, /*min_acc=*/0.70) == DrafterKind::Dflash2,
              "Wave 3 3-way 2x75K: prefers plain DFlash-2 when C=2 && ctx>=32K && !think && !high_entropy");
        check(conc.choose(2, true, 75000, false, 0.70) == DrafterKind::Dflash2,
              "Wave 3 3-way 2x75K: --reproducible also routes normal 2x75K to plain DFlash-2");
        check(slot.choose(2, false, &conc, 75000, false, 0.70) == DrafterKind::Dflash2 &&
                  is_block_drafter(DrafterKind::Dflash2),
              "Wave 3 3-way 2x75K: SlotArbiter routes normal 2x75K to Dflash2 (recognized as block drafter)");

        // Under <think>: routes to MTP!
        check(conc.choose(2, false, 75000, /*any_think=*/true, 0.75) == DrafterKind::Mtp,
              "Wave 3 3-way 2x75K: routes to Mtp when any slot is inside <think>");

        // Under high-entropy (min_acc <= 0.50): routes to MTP!
        check(conc.choose(2, false, 75000, false, /*min_acc=*/0.45) == DrafterKind::Mtp,
              "Wave 3 3-way 2x75K: routes to Mtp under high-entropy (min_acc <= 0.50)");

        // C=3 at 75K and C>=4 anywhere: always MTP!
        check(conc.choose(3, false, 75000, false, 0.80) == DrafterKind::Mtp &&
                  conc.choose(4, false, 2048, false, 0.90) == DrafterKind::Mtp,
              "Wave 3 3-way: C=3 long-ctx and C>=4 route unconditionally to Mtp");
    }

    // 2. Pack with DMTP + MTP only (`has_dflash2=false`): 2x75K still routes to MTP (314.9 vs dmtp 271.2)!
    {
        ConcurrencyArbiter conc;
        conc.configure(DrafterCaps{/*has_dflash2=*/false, /*has_dmtp=*/true, /*has_mtp=*/true});
        check(conc.choose(2, false, 75000, false, 0.80) == DrafterKind::Mtp,
              "Wave 3 3-way 2x75K (dmtp+mtp): routes to Mtp when plain DFlash-2 is absent");
    }

    // 3. Fast 4-round prose-to-MTP entry in deterministic --reproducible mode:
    {
        SlotArbiter a, b;
        for (int r = 0; r < SlotArbiter::kFastProseDwell; ++r) {
            check(a.choose(1, true, 1.0) == DrafterKind::Block, "Wave 3 repro fast prose: holds Block before r4");
            a.observe_round(DrafterKind::Block, 2, 7, 5.0, true, 8);
            b.observe_round(DrafterKind::Block, 2, 7, 400.0, true, 8);
        }
        check(a.choose(1, true, 1.0) == DrafterKind::Mtp && b.choose(1, true, 1.0) == DrafterKind::Mtp &&
                  a.switches == 1 && b.switches == 1,
              "Wave 3 repro fast prose: switches Block->Mtp deterministically at round 4 regardless of wall-clock");
    }
}

void test_wave4_arbiter_v4() {
    // 1. DFlash-2 6/7 = 85.71% sustained code engages struct_locked at round 6 (BEFORE kMinDwell=8) with 0 MTP probes!
    {
        SlotArbiter arb;
        arb.configure_caps(DrafterCaps{/*has_dflash2=*/true, /*has_dmtp=*/false, /*has_mtp=*/true});
        for (int r = 0; r < SlotArbiter::kStructLockDwell; ++r) {
            check(arb.choose(1, false, 1.0) == DrafterKind::Block, "Wave 4 Arbiter v4: holds Block on 6/7 code");
            arb.observe_round(DrafterKind::Block, 7, 7, 20.0, false, 8);   // 6/7 = 0.8571 >= kStructLockAcc (0.85)
        }
        check(arb.struct_locked && arb.probes == 0,
              "Wave 4 Arbiter v4: DFlash-2 6/7 (85.7%) engages struct_locked at round 6 with 0 MTP probes");
        for (int r = 0; r < 50; ++r) {
            check(arb.choose(1, false, 1.0) == DrafterKind::Block && !arb.probing,
                  "Wave 4 Arbiter v4: 6/7 code stays locked with 0 periodic probes");
            arb.observe_round(DrafterKind::Block, 7, 7, 20.0, false, 8);
        }
        check(arb.probes == 0 && arb.switches == 0,
              "Wave 4 Arbiter v4: 56 rounds of 6/7 DFlash-2 code incur exactly 0 MTP probes");
    }

    // 2. Plain DFlash-2 medium-high acceptance code (5/7..6/7, below struct_lock) skips MTP probes cleanly!
    {
        SlotArbiter arb;
        arb.configure_caps(DrafterCaps{/*has_dflash2=*/true, /*has_dmtp=*/false, /*has_mtp=*/true});
        for (int r = 0; r < 20; ++r) {
            check(arb.choose(1, false, 1.0) == DrafterKind::Block && !arb.probing,
                  "Wave 4 Arbiter v4: plain DFlash-2 code (acc~0.75) skips eager round-8 MTP probe");
            const int kept = (r & 1) ? 7 : 6;
            arb.observe_round(DrafterKind::Block, kept, 7, 22.0, false, 8);
        }
        check(arb.probes == 0 && arb.switches == 0,
              "Wave 4 Arbiter v4: 20 rounds of plain DFlash-2 code incur 0 MTP probes");
    }

    // 3. Exponential probe backoff (32 -> 64 -> 128 -> 256) on >= +12% clear winner + immediate reset on acc shift >= 0.15!
    // Exercised on DMTP+MTP pack (where productive plain-DFlash-2 skip does not short-circuit periodic probes).
    {
        SlotArbiter arb;
        arb.configure_caps(DrafterCaps{/*has_dflash2=*/false, /*has_dmtp=*/true, /*has_mtp=*/true});
        check(arb.probe_interval == SlotArbiter::kProbeEvery, "Wave 4 backoff: starts at kProbeEvery=32");
        for (int r = 0; r < 32; ++r)
            arb.observe_round(DrafterKind::Block, (r & 1) ? 6 : 5, 7, ((r & 1) ? 6.0 : 5.0) / 0.30, false, 8);
        check(arb.choose(1, false, 1.0) == DrafterKind::Mtp && arb.probing,
              "Wave 4 backoff: 1st periodic probe fires at round 32");
        for (int r = 0; r < SlotArbiter::kProbeLen; ++r)
            arb.observe_round(DrafterKind::Mtp, 4, 5, 4.0 / 0.20, false, 6);
        check(!arb.probing && arb.active == DrafterKind::Block && arb.probe_interval == 64 && arb.rollbacks == 1,
              "Wave 4 backoff: dominant Block (+50%) backs off probe_interval 32 -> 64");

        // Next 63 rounds MUST NOT probe; 64th triggers 2nd probe -> backs off to 128!
        bool premature = false;
        for (int r = 0; r < 63; ++r) {
            if (arb.choose(1, false, 1.0) != DrafterKind::Block || arb.probing) premature = true;
            arb.observe_round(DrafterKind::Block, (r & 1) ? 6 : 5, 7, ((r & 1) ? 6.0 : 5.0) / 0.30, false, 8);
        }
        check(!premature, "Wave 4 backoff: holds Block with 0 probes across 63 rounds");
        arb.observe_round(DrafterKind::Block, 5, 7, 5.0 / 0.30, false, 8);
        check(arb.choose(1, false, 1.0) == DrafterKind::Mtp && arb.probing,
              "Wave 4 backoff: 2nd periodic probe fires at interval 64");
        for (int r = 0; r < SlotArbiter::kProbeLen; ++r)
            arb.observe_round(DrafterKind::Mtp, 4, 5, 4.0 / 0.20, false, 6);
        check(arb.probe_interval == 128, "Wave 4 backoff: backs off 64 -> 128 on repeated dominant rollback");

        // Sudden acceptance drop (>= 0.15 into prose) immediately resets probe_interval to 32 and triggers probe!
        bool prose_shifted = false;
        for (int r = 0; r < 12; ++r) {
            arb.observe_round(DrafterKind::Block, 2, 7, 15.0, false, 8);
            if (arb.choose(1, false, 1.0) == DrafterKind::Mtp && arb.probing) {
                prose_shifted = true;
                break;
            }
        }
        check(prose_shifted && arb.probe_interval == SlotArbiter::kProbeEvery,
              "Wave 4 backoff: regime shift (>=0.15 acc drop) resets probe_interval to 32 and probes promptly");
    }

    // 4. ConcurrencyArbiter exponential backoff (64 -> 128 -> 256), skip_timing immunity, and repeated-loss backoff!
    {
        ConcurrencyArbiter conc;
        conc.configure(DrafterCaps{/*has_dflash2=*/true, /*has_dmtp=*/false, /*has_mtp=*/true});
        // Non-productive C2 (3 kept/slot = 6 total < 4/slot) runs ProbeMtp and backs off 64 -> 128 on +43% win!
        for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r)
            conc.observe(2, DrafterKind::Block, 6, 20.0, false, 2048);   // 0.30 tok/ms
        for (int r = 0; r < ConcurrencyArbiter::kProbeLen; ++r)
            conc.observe(2, DrafterKind::Mtp, 4, 20.0, false, 2048);     // 0.20 tok/ms (+50% Block win)
        check(conc.choose(2, false, 2048) == DrafterKind::Block && conc.buckets[0].probe_interval == 128,
              "Wave 4 C2 backoff: dominant DFlash-2 (+50%) immediately starts probe_interval at 128");

        const double before_b = conc.buckets[0].block_tok_ms;
        conc.observe(2, DrafterKind::Block, 2, 500.0, false, 2048, /*skip_timing=*/true);
        check(conc.buckets[0].block_tok_ms == before_b,
              "Wave 4 C2 skip_timing: switch/flush round leaves block_tok_ms EWMA uncontaminated");

        // Progressive backoff on repeated lost probes (Opus steady-state invariant): 64, 64, 128, 256!
        ConcurrencyArbiter steady;
        std::vector<int> gaps;
        for (int since = 0, r = 0; r < 1200; ++r) {
            const DrafterKind d = steady.choose(2, false, 2048);
            if (d == DrafterKind::Mtp) {
                if (since > 0) gaps.push_back(since);
                since = 0;
            } else {
                ++since;
            }
            steady.observe(2, d, d == DrafterKind::Mtp ? 7 : 8, 20.0, false, 2048);   // 0.40 vs 0.35 (+14% < 25%)
        }
        check(gaps.size() >= 5 && gaps[1] == 64 && gaps[2] == 64 && gaps[3] == 128 && gaps[4] == 256,
              "Wave 4 C2 steady-state: repeated lost periodic probes back off 64 -> 64 -> 128 -> 256");
    }

    // 5. SlotArbiter skip_timing=true & suffix-copied windows preserve rates; 2x75K text_acc resists brief hard passages!
    {
        SlotArbiter arb;
        arb.observe_round(DrafterKind::Block, 6, 7, 100.0, false, 8);   // warmup round 0 skipped
        arb.observe_round(DrafterKind::Block, 6, 7, 20.0, false, 8);    // warm round 1 -> 0.30 tok/ms
        const double rate0 = arb.block_tok_ms;
        const int dwell0 = arb.dwell;
        check(rate0 > 0.29 && rate0 < 0.31, "Wave 4 SlotArbiter: warm round establishes exact rate");
        arb.observe_round(DrafterKind::Block, 6, 7, 450.0, false, 8, /*skip_timing=*/true);
        check(arb.block_tok_ms == rate0 && arb.dwell == dwell0 + 1,
              "Wave 4 SlotArbiter skip_timing: updates dwell/acceptance while ignoring 450 ms flush spike");
        arb.observe_round(DrafterKind::Block, 8, 0, 10.0, false, 8);    // suffix-copied rows (offered==0, rows==8)
        check(arb.block_tok_ms == rate0,
              "Wave 4 SlotArbiter copied: suffix-copied window leaves drafter tok/ms untouched");

        // 2x75K multi-round text_acc resilience + recovery after 32 rounds on MTP (Opus fix)
        ConcurrencyArbiter conc;
        conc.configure(DrafterCaps{/*has_dflash2=*/true, /*has_dmtp=*/false, /*has_mtp=*/true});
        SlotArbiter slot;
        slot.configure_caps(conc.caps());
        for (int r = 0; r < 40; ++r) slot.observe_round(DrafterKind::Dflash2, 5, 6, 40.0, false, 8, false, true);
        for (int r = 0; r < 5; ++r) slot.observe_round(DrafterKind::Dflash2, 1, 6, 40.0, false, 8, false, true);
        check(slot.choose(2, false, &conc, 75000, false, 0.70) == DrafterKind::Dflash2,
              "Wave 4 2x75K text_acc: brief 5-round hard passage keeps Dflash2");
        for (int r = 0; r < 40; ++r) slot.observe_round(DrafterKind::Dflash2, 2, 6, 40.0, false, 8, false, true);
        check(slot.choose(2, false, &conc, 75000, false, 0.70) == DrafterKind::Mtp,
              "Wave 4 2x75K text_acc: lasting high entropy moves to Mtp");
        for (int r = 0; r < SlotArbiter::kProbeEvery; ++r)
            slot.observe_round(DrafterKind::Mtp, 3, 5, 40.0, false, 6, false, true);
        check(slot.choose(2, false, &conc, 75000, false, 0.70) == DrafterKind::Dflash2,
              "Wave 4 2x75K text_acc: recovers to Dflash2 after kProbeEvery rounds on Mtp instead of trapping forever");
    }
}

void test_file_block_rows() {
    basalt::core::DraftRuleAdapt history;
    const float mixed[] = {0.96f, 0.90f, 0.60f, 0.55f, 0.50f};
    const float code[] = {0.999f, 0.999f, 0.999f, 0.999f, 0.999f};
    for (int i = 0; i < 6; ++i) history.observe_ms(2, 40.0);
    history.observe_ms(6, 800.0);
    history.observe_ms(6, 700.0);
    check(file_block_rows(history, mixed, 6) == 6, "graph capture and a single warm size do not set the price");
    for (int i = 0; i < 6; ++i) history.observe_ms(6, 100.0);
    const int priced = file_block_rows(history, mixed, 6);
    check(priced >= 2 && priced < 6, "expensive SSD rows trim low-confidence tails");
    check(file_block_rows(history, code, 6) == 6 && file_block_rows(history, code, 4) == 4,
          "confident blocks keep the full allowed width");
    check(file_block_rows(history, nullptr, 1) == 1 && file_block_rows(history, nullptr, 24) == 24,
          "the anchor and wide series bypass file pricing");
    basalt::core::DraftRuleAdapt flat;
    for (int i = 0; i < 8; ++i) {
        flat.observe_ms(2, 40.0);
        flat.observe_ms(6, 41.0);
    }
    check(file_block_rows(flat, mixed, 6) == 6, "cheap extra rows leave the same proposals intact");
}

void test_block_selection() {
    using basalt::program::GpuMode;
    basalt::models::qwen4exp::Options o;
    o.serve = true;
    o.gpus.mode = GpuMode::One;
    check(!select_dmtp(o, true) && select_dmtp(o, false), "implicit auto chooses a plain block when present");
    o.drafter = "auto";
    check(!select_dmtp(o, true) && select_dmtp(o, false), "explicit auto keeps the same block preference");
    o.drafter = "dmtp";
    check(select_dmtp(o, true), "explicit DMTP overrides the block preference");
    o.drafter = "mtp";
    check(!select_dmtp(o, true), "explicit MTP stays independent");
    o.drafter = "dflash2";
    check(!select_dmtp(o, true), "explicit DFlash-2 stays independent");
    o.drafter.clear();
    o.serve = false;
    check(select_dmtp(o, true), "standalone generation retains its DMTP preference");
    o.serve = true;
    o.gpus.mode = GpuMode::Peer;
    check(select_dmtp(o, true), "peers retain their DMTP preference");
    o.gpus.mode = GpuMode::Split;
    check(!select_dmtp(o, false), "layer splits exclude DMTP");
    o.gpus.mode = GpuMode::Tensor;
    check(!select_dmtp(o, false), "tensor splits exclude DMTP");
}

void test_dflash2_regimes() {
    const DrafterCaps caps{true, false, true};
    SlotArbiter a;
    a.configure_caps(caps);
    for (int r = 0; r < 2 * SlotArbiter::kProbeEvery; ++r) {
        const auto mode = a.choose(1, false, 1.0);
        a.observe_round(mode, 6 + r % 2, 7, 24.0, false, 8);
    }
    check(!a.struct_locked && a.probes == 0, "productive mixed DFlash-2 blocks avoid MTP probes");
    for (int r = 0; r < 8 && !a.probing; ++r) {
        a.observe_round(DrafterKind::Block, 2, 7, 20.0, false, 8);
        a.choose(1, false, 1.0);
    }
    check(a.probing, "a drop in yield reopens prose probing");
    const auto long_ctx = ConcurrencyArbiter::kLongCtxConcurrent;
    check(a.choose(1, false, 1.0, long_ctx) == DrafterKind::Mtp && a.probing,
          "a pending MTP probe runs on across the context threshold");
    ThinkTagConfig tags;
    tags.open_id = 100;
    tags.close_id = 101;
    a.configure_think(tags);
    a.observe_tokens(&tags.open_id, 1);
    check(a.choose(1, false, nullptr, long_ctx) == DrafterKind::Mtp, "thinking takes precedence at long context");
    a.observe_tokens(&tags.close_id, 1);
    check(a.choose(1, true, nullptr, long_ctx) == DrafterKind::Dflash2, "long-context reproducible resumes DFlash-2");
    a.reset();
    a.observe_round(DrafterKind::Block, 1, 0, 900.0, false, 1);
    check(a.dwell == 0 && a.block_tok_ms == 0.0, "anchor-only windows carry no drafter timing");
    a.observe_round(DrafterKind::Mtp, 5, 6, 10.0, false, 7, false, true);
    check(a.dwell == 0 && a.mtp_tok_ms == 0 && a.mtp_acc > 0.60, "batch updates acceptance without pricing solo");
    for (int i = 0; i < SlotArbiter::kFastProseDwell; ++i)
        a.observe_round(DrafterKind::Block, 3, 7, i ? 20.0 : 100.0, false);
    check(a.block_tok_ms == 0.15, "solo pricing excludes initial graph warmup");
    for (int i = 0; i < SlotArbiter::kProbeLen; ++i)
        a.observe_round(a.choose(1, false, 1.0), 3, 5, i ? 17.0 : 90.0, false);
    check(a.active == DrafterKind::Mtp, "one catch-up round does not hide a steady MTP prose win");
    a.reset();
    for (int i = 0; i < SlotArbiter::kFastProseDwell; ++i)
        a.observe_round(DrafterKind::Block, 3, 7, 20.0, false);
    for (int i = 0; i < SlotArbiter::kProbeLen; ++i)
        a.observe_round(a.choose(1, false, 1.0), 1, 0, 15.0, false, 1);
    check(!a.probing && a.rollbacks == 1 && a.active == DrafterKind::Block && a.mtp_acc == 0.60,
          "an MTP probe with no usable drafts ends without fabricating acceptance");

    ConcurrencyArbiter c;
    c.configure(caps);
    for (int i = 0; i < c.kProbeLen; ++i)
        c.observe(2, DrafterKind::Block, 10, i ? 30.0 : 300.0, false);
    check(c.choose(2, false) == DrafterKind::Block, "productive C2 DFlash-2 avoids the initial MTP excursion");
    for (int i = 0; i < c.kProbeEvery; ++i) c.observe(2, DrafterKind::Block, 10, 30.0, false);
    check(c.choose(2, false) == DrafterKind::Block, "productive C2 stays on DFlash-2 across periodic probes");
    for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Block, 4, 30.0, false);
    check(c.choose(2, false) == DrafterKind::Mtp, "a sustained yield drop admits the deferred C2 probe");
    c.reset();
    for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Block, 6, i ? 30.0 : 300.0, false);
    for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Mtp, 6, 29.5, false);
    check(c.choose(2, false) == DrafterKind::Block, "a small C2 lead inside the margin leaves Block selected");
    c.reset();
    for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Block, 6, 30.0, false);
    for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Mtp, 6, i ? 24.0 : 300.0, false);
    check(c.choose(2, false) == DrafterKind::Mtp, "low-yield C2 still finds MTP despite a cold transition");
}

void test_rate_lead() {
    RateLead lead;
    lead.observe(1.2, 1.0, 0.0);
    check(std::abs(lead.mean - std::log(1.2)) < 1e-12 && lead.moves_to(DrafterKind::Mtp),
          "RateLead: a comparison without noise is taken as it is");
    lead.observe(1.0, 1.25, 0.0);
    check(lead.moves_to(DrafterKind::Block), "RateLead: the lead follows when the drafters' rates change");
    RateLead noisy;
    noisy.observe(1.5, 1.0, 0.25);
    check(noisy.mean > 0.0 && !noisy.moves_to(DrafterKind::Mtp), "RateLead: one noisy comparison moves nothing");
    for (int i = 0; i < 20; ++i) noisy.observe(1.2, 1.0, 0.25);
    check(noisy.moves_to(DrafterKind::Mtp), "RateLead: noisy comparisons that agree add up");
    const RateLead before = noisy;
    noisy.observe(0.0, 1.0, 0.0);
    noisy.observe(1.0, 0.0, 0.0);
    check(noisy.mean == before.mean && noisy.var == before.var, "RateLead: a drafter without a rate says nothing");
    const RateLead tie{RateLead::kMargin / 2};
    check(!tie.moves_to(DrafterKind::Mtp) && !tie.moves_to(DrafterKind::Block), "RateLead: a tie leaves either side in place");
}

void test_plain_solo_by_yield() {
    const DrafterCaps plain{true, false, true};
    const auto far = ConcurrencyArbiter::kLongCtxConcurrent;
    // One solo round on the chosen drafter: `kept` tokens from `drafts` drafts and the anchor.
    const auto round = [](SlotArbiter& a, int64_t pos, int kept, int drafts, double ms = 14.0, bool reproducible = false) {
        const DrafterKind k = a.choose(1, reproducible, nullptr, pos);
        a.observe_round(k, kept, drafts, ms, reproducible, drafts + 1);
        return k;
    };

    SlotArbiter a;
    a.configure_caps(plain);
    for (int r = 0; r < SlotArbiter::kMinDwell; ++r)
        check(round(a, far, 2, 2) == DrafterKind::Dflash2, "long context: an answer starts on DFlash-2");
    for (int r = 0; r < 2 * SlotArbiter::kMinDwell; ++r)
        check(round(a, far, 2, 2) == DrafterKind::Mtp, "long context: text that leaves blocks thin runs on MTP");
    check(a.switches == 1 && a.probes == 0, "long context: the move to MTP takes no probe");
    int back = 0;
    while (back < SlotArbiter::kMinDwell && round(a, far, 6, 7) == DrafterKind::Mtp) ++back;
    check(back < SlotArbiter::kMinDwell && a.switches == 2 && a.probes == 0,
          "long context: text that fills blocks returns to DFlash-2 without a probe");
    bool held = true;
    for (int r = 0; r < 4 * SlotArbiter::kProbeEvery; ++r) held = held && round(a, far, 6, 7) == DrafterKind::Dflash2;
    check(held && a.probes == 0, "long context: productive blocks stay on DFlash-2 without probes");

    // Moderate-yield (kept = 3 < kProductiveBlock, acc = 67%) long-context prose shifts to MTP with zero probe tax.
    SlotArbiter mod;
    mod.configure_caps(plain);
    for (int r = 0; r < SlotArbiter::kMinDwell; ++r)
        check(round(mod, far, 3, 3) == DrafterKind::Dflash2, "long context: moderate-yield starts on DFlash-2");
    check(round(mod, far, 3, 3) == DrafterKind::Mtp && mod.switches == 1 && mod.probes == 0,
          "long context: sub-productive yield (kept < 4) moves cleanly to MTP without a probe");

    // MTP keeps being compared: a block drafter that is faster here takes the text back, for the next request too.
    a.reset();
    for (int r = 0; r < 8 * SlotArbiter::kProbeEvery; ++r) {
        const DrafterKind k = a.choose(1, false, nullptr, far);
        a.observe_round(k, 2, 2, k == DrafterKind::Mtp ? 20.0 : 14.0, false, 3);
    }
    check(a.active == DrafterKind::Block && a.lead[1].moves_to(DrafterKind::Block),
          "long context: a faster DFlash-2 wins thin text back");
    const double learned = a.lead[1].mean;
    a.reset();
    check(a.lead[1].mean == learned && a.lead[0].mean == SlotArbiter{}.lead[0].mean,
          "the lead outlives a request, apart for short and long contexts");
    int away = 0;
    for (int r = 0; r < SlotArbiter::kProbeEvery; ++r) away += round(a, far, 2, 2) == DrafterKind::Mtp;
    check(away == SlotArbiter::kProbeLen && a.active == DrafterKind::Block && a.switches == 0,
          "long context: the next request keeps to what was learned but for its first probe");
    a.reset();
    a.lead[0].mean = 0.2;
    for (int r = 0; r < SlotArbiter::kMinDwell; ++r) round(a, 0, 2, 2);
    check(a.choose(1, false, nullptr, 0) == DrafterKind::Mtp && a.probes == 0,
          "short context: a learned lead moves thin text without a probe");

    // --reproducible: the same choices whatever the clock says
    SlotArbiter fast, slow;
    fast.configure_caps(plain);
    slow.configure_caps(plain);
    bool same = true;
    int on_mtp = 0, on_block = 0;
    for (int r = 0; r < 96; ++r) {
        const int kept = r / 24 % 2 == 0 ? 2 : 6, drafts = kept == 2 ? 2 : 7;
        const DrafterKind k = round(fast, far, kept, drafts, 5.0, true);
        same = same && k == round(slow, far, kept, drafts, 400.0, true);
        ++(k == DrafterKind::Mtp ? on_mtp : on_block);
    }
    check(same && on_mtp >= 24 && on_block >= 24 && fast.probes == 0,
          "--reproducible: a long context follows the yield alone, whatever the clock says");

    // Equal drafters whose rounds keep 1 to 4 tokens at random: the slot settles instead of following the luck of a probe.
    SlotArbiter tie;
    tie.configure_caps(plain);
    uint32_t x = 1;
    for (int r = 0; r < 4000; ++r) {
        x = x * 1664525u + 1013904223u;
        round(tie, 0, 1 + (int) (x >> 30), 3);
    }
    check(tie.switches <= 8 && tie.probes <= 40,
          "short context: a noisy tie neither wanders between the drafters nor keeps probing");

    // A probe that wins by less than its own scatter moves nothing, and the next one waits twice as long.
    SlotArbiter luck;
    luck.configure_caps(plain);
    const int block[] = {1, 4, 2, 3}, mtp[] = {3, 4, 2, 3};
    for (int r = 0; !luck.probing && r < SlotArbiter::kProbeEvery; ++r) round(luck, 0, block[r % 4], 3);
    for (int kept : mtp) luck.observe_round(DrafterKind::Mtp, kept, 3, 14.0, false, 4);
    check(luck.mtp_tok_ms > luck.block_tok_ms * SlotArbiter::kSwitchMargin && !luck.probing &&
              luck.active == DrafterKind::Block && luck.probe_interval == 2 * SlotArbiter::kProbeEvery,
          "short context: a lucky probe leaves the block drafter in place and doubles the wait for the next");
}

void test_plain_c2_noise() {
    ConcurrencyArbiter c;
    c.configure({true, false, true});
    const int block[] = {6, 3, 8, 4}, mtp[] = {6, 7, 3, 6};
    for (int kept : block) c.observe(2, DrafterKind::Block, kept, 30.0, false);
    for (int kept : mtp) c.observe(2, DrafterKind::Mtp, kept, 29.0, false);
    check(c.mtp_vs_block_ratio(2) > ConcurrencyArbiter::kSwitchMargin && c.choose(2, false) == DrafterKind::Block,
          "C2: a probe won within its own scatter leaves the slots on the block");
    for (int r = 0; r < 40 * ConcurrencyArbiter::kProbeEvery; ++r) {
        const DrafterKind k = c.choose(2, false);
        c.observe(2, k, block[r % 4], k == DrafterKind::Mtp ? 20.0 : 30.0, false);
    }
    check(c.choose(2, false) == DrafterKind::Mtp, "C2: a real MTP lead is found through the scatter");
}

void test_wave7_hybrid_arbiter() {
    const DrafterCaps plain{true, false, true};
    const auto far = ConcurrencyArbiter::kLongCtxConcurrent;
    const auto round = [](SlotArbiter& a, int64_t pos, int kept, int drafts, double ms, bool reproducible = false) {
        const DrafterKind k = a.choose(1, reproducible, nullptr, pos);
        a.observe_round(k, kept, drafts, ms, reproducible, drafts + 1);
        return k;
    };

    // 1. 100K C1 fast 4-round zero-probe exit on low-acc prose (offered=7, kept=3 -> round_acc=2/7=0.286 <= 0.48).
    {
        SlotArbiter a;
        a.configure_caps(plain);
        for (int r = 0; r < SlotArbiter::kFastProseDwell; ++r)
            check(round(a, far, 3, 7, 22.0) == DrafterKind::Dflash2,
                  "W7 100K C1: starts on DFlash-2 during initial 4-round fast window");
        check(a.choose(1, false, nullptr, far) == DrafterKind::Mtp && a.switches == 1 && a.probes == 0,
              "W7 100K C1: exits directly to MTP at round 4 via pooled long-ctx lead with 0 probes");
    }

    // 2. 100K C1 hysteresis band (thin_cut=4.5, return_cut=5): moderate-yield 4.0..4.4 exits cleanly to MTP and
    //    NEVER ping-pongs back to slow long-ctx DFlash-2 while mtp_kept stays in [4.0, 4.9], yet returns at >= 5.0!
    {
        SlotArbiter a;
        a.configure_caps(plain);
        for (int r = 0; r < SlotArbiter::kMinDwell; ++r) (void) round(a, far, 4, 7, 24.0);
        check(a.choose(1, false, nullptr, far) == DrafterKind::Mtp && a.probes == 0,
              "W7 100K C1: moderate kept=4.0 (< 4.5 thin_cut) shifts cleanly to MTP without probing");
        bool stayed_mtp = true;
        for (int r = 0; r < 24; ++r) {
            const int kept = (r % 2 == 0) ? 4 : 5;   // mean 4.5 < 5.0 return_cut
            const DrafterKind k = a.choose(1, false, nullptr, far);
            if (k != DrafterKind::Mtp) stayed_mtp = false;
            a.observe_round(k, kept, 6, 22.0, false, 7);
        }
        check(stayed_mtp && a.switches == 1 && a.probes == 0,
              "W7 100K C1: +0.5 tok hysteresis holds MTP across kept=4..5 without ping-ponging back to DFlash-2");
        int back = 0;
        while (back < SlotArbiter::kMinDwell && round(a, far, 6, 6, 24.0) == DrafterKind::Mtp) ++back;
        check(back < SlotArbiter::kMinDwell && a.active == DrafterKind::Block && a.switches == 2 && a.probes == 0,
              "W7 100K C1: sustained >= 5.0 kept/round returns cleanly to DFlash-2 with 0 probes");
    }

    // 3. Cross-request Prose -> Conversational (community-1): a prior Prose prompt biasing lead[0] > 0.02 MUST NOT
    //    switch Conversational onto a slower MTP when MTP loses the live probe, AND steady kept=4 DFlash-2 runs with 0 probes.
    {
        SlotArbiter a;
        a.configure_caps(plain);
        a.lead[0].mean = 0.25;   // strongly biased toward MTP from prior short-ctx Prose requests!
        // 3a. Conversational keeping 4 tokens/round out of 7 drafts (round_acc = 3/7 = 0.429): 0 probes!
        for (int r = 0; r < 2 * SlotArbiter::kProbeEvery; ++r) {
            const DrafterKind k = round(a, 0, 4, 7, 18.0);
            if (k != DrafterKind::Block) { check(false, "W7 Conv kept=4 unexpectedly left Block"); break; }
        }
        check(a.active == DrafterKind::Block && a.probes == 0 && a.switches == 0,
              "W7 Conv: steady kept=4 on 7-draft DFlash-2 skips MTP probes completely despite biased Prose lead[0]");

        // 3b. Conversational keeping 3.5 tokens/round (3 and 4 alternating, DFlash-2 16ms > MTP 20ms):
        //     MTP loses the probe -> MUST stay on Block despite biased lead[0]=0.25 AND must NOT pollute lead[0]!
        a.reset();
        const double lead_before = a.lead[0].mean;
        for (int r = 0; r < 24; ++r) {
            const int kept = (r % 2 == 0) ? 3 : 4;
            const DrafterKind k = a.choose(1, false, nullptr, 0);
            a.observe_round(k, kept, 7, k == DrafterKind::Mtp ? 20.0 : 16.0, false, 8);
        }
        check(a.active == DrafterKind::Block && a.switches == 0 && a.rollbacks >= 1 && a.lead[0].mean == lead_before,
              "W7 Conv: slower MTP probe loser never overrides DFlash-2 despite biased lead[0] and leaves lead[0] unpolluted");
    }

    // 4. Short-ctx Prose -> Conversational/Code upshift recovery: once on MTP in prose, an upward shift in
    //    acceptance + yield (>= 3.0 kept) triggers an early Block probe instead of waiting kProbeEvery=32 rounds.
    {
        SlotArbiter a;
        a.configure_caps(plain);
        a.lead[0].mean = 0.20;
        for (int r = 0; r < SlotArbiter::kFastProseDwell; ++r) (void) round(a, 0, 2, 7, 16.0);
        check(a.choose(1, false, nullptr, 0) == DrafterKind::Mtp && a.probes == 0,
              "W7 Prose: learned lead[0] gives fast 4-round zero-probe exit on low-acc short-ctx prose");
        for (int r = 0; r < SlotArbiter::kMinDwell; ++r) (void) round(a, 0, 2, 6, 13.0);
        check(a.active == DrafterKind::Mtp && a.mtp_acc < 0.45, "W7 Prose: settled on MTP during low-acc prose");
        // Regime shifts to Conversational (alternating kept=3/4 -> mean 3.5 in [3.0, 4.0), so yield-only return_cut=4
        // does NOT fire; plain_upshift must trigger a Block probe and recover when Block is faster at 11ms vs MTP 18ms).
        bool recovered = false;
        for (int r = 0; r < 24; ++r) {
            const int kept = (r % 2 == 0) ? 3 : 4;
            const DrafterKind k = a.choose(1, false, nullptr, 0);
            a.observe_round(k, kept, 4, k == DrafterKind::Block ? 11.0 : 18.0, false, 5);
            if (a.active == DrafterKind::Block) { recovered = true; break; }
        }
        check(recovered && a.switches >= 2 && a.probes >= 1,
              "W7 Prose->Conv: plain upshift triggers prompt Block probe (< kProbeEvery) and recovers at kept=3.5");
    }

    // 4b. --reproducible 100% clock-independence across the new Wave 7 100K fast-exit & hysteresis paths.
    {
        SlotArbiter fast, slow;
        fast.configure_caps(plain);
        slow.configure_caps(plain);
        bool same = true;
        for (int r = 0; r < 64; ++r) {
            const int kept = (r < 24) ? 3 : ((r < 44) ? 4 : 6);
            const int drafts = (r < 44) ? 7 : 6;
            const DrafterKind kf = round(fast, far, kept, drafts, 5.0, true);
            const DrafterKind ks = round(slow, far, kept, drafts, 500.0, true);
            same = same && (kf == ks);
        }
        check(same && fast.probes == 0 && slow.probes == 0 && fast.active == DrafterKind::Block,
              "W7 --reproducible: 100% clock-independent across fast-exit, hysteresis band, and high-yield return");
    }

    // 5. Never switch to a probe loser in ConcurrencyArbiter C2 even when pooled lead favors the alt!
    {
        ConcurrencyArbiter c;
        c.configure(plain);
        c.buckets[0].lead.mean = 0.30;   // strongly biased toward MTP
        for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Block, 6, 20.0, false);   // 0.30 tok/ms
        for (int i = 0; i < c.kProbeLen; ++i) c.observe(2, DrafterKind::Mtp, 6, 25.0, false);     // 0.24 tok/ms (LOSER!)
        check(c.choose(2, false) == DrafterKind::Block,
              "W7 C2: never switches to a slower MTP probe loser even with biased pooled lead");
    }

    // 6. Stale yield reset on move_to() & Gate 2 </think> prevents immediate cross-regime bounce-back.
    {
        SlotArbiter a;
        a.configure_caps(plain);
        ThinkTagConfig tags;
        tags.open_id = 100;
        tags.close_id = 101;
        a.configure_think(tags);
        a.mtp_kept = 6.0;   // simulate stale high yield from an earlier regime before moving to MTP
        for (int r = 0; r < SlotArbiter::kFastProseDwell; ++r) (void) round(a, far, 2, 7, 20.0);
        check(a.choose(1, false, nullptr, far) == DrafterKind::Mtp && a.active == DrafterKind::Mtp && a.mtp_kept == 0.0,
              "W7 move_to(Mtp): resets stale mtp_kept to 0 so prior yield cannot trigger bounce-back");
        a.observe_tokens(&tags.open_id, 1);
        for (int r = 0; r < 4; ++r) (void) round(a, far, 6, 6, 20.0);
        a.observe_tokens(&tags.close_id, 1);
        check(a.active == DrafterKind::Block && a.block_kept == 0.0 && a.choose(1, false, nullptr, far) == DrafterKind::Dflash2,
              "W7 Gate 2 </think>: resets stale block_kept to 0 so post-think DFlash-2 does not immediately bounce");
    }

    // 7. Full-width vs capped long-ctx windows + --reproducible isolation from prior lead[1] + 4-round mixed chat probe (Astra).
    {
        for (bool repro : {false, true}) {
            SlotArbiter a;
            a.configure_caps(plain);
            if (repro) a.lead[1].mean = -0.5;   // previous timed request must not affect deterministic replay
            for (int i = 0; i < a.kFastProseDwell; ++i) {
                const auto used = a.choose(1, repro, nullptr, far);
                check(used == DrafterKind::Dflash2, "W7 long-ctx full-width: samples 4 blocks before leaving");
                a.observe_round(used, 3, 7, 23.0, repro, 8);
            }
            bool stable = true;
            for (int i = 0; i < 4 * a.kProbeEvery; ++i) {
                const auto used = a.choose(1, repro, nullptr, far);
                stable &= used == DrafterKind::Mtp && !a.probing;
                a.observe_round(used, 4, 4, 15.0, repro, 5, i == 0);
            }
            check(stable && a.switches == 1 && a.probes == 0,
                  "W7 long-ctx: enters MTP directly at r4 and 4/4 kept never bounces back (live & --reproducible)");
            check(a.choose(2, repro, nullptr, far) == DrafterKind::Dflash2,
                  "W7 C2: long-context C2 still uses its own DFlash-2 rule");
        }

        SlotArbiter capped;
        capped.configure_caps(plain);
        for (int i = 0; i < capped.kFastProseDwell; ++i)
            capped.observe_round(capped.choose(1, false, nullptr, far), 2, 2, 14.0, false, 3);
        check(capped.choose(1, false, nullptr, far) == DrafterKind::Dflash2 && !capped.probing,
              "W7 capped long-ctx: narrow 2-draft windows wait full kMinDwell without premature exit");

        SlotArbiter chat;
        chat.configure_caps(plain);
        // Short-ctx Conversational at ~55% acc (3..4 kept / 5 drafts) must NOT prematurely probe MTP at round 4.
        for (int i = 0; i < chat.kFastProseDwell; ++i)
            chat.observe_round(chat.choose(1, false, nullptr), 3 + i % 2, 5, 24.0, false, 6);
        check(chat.choose(1, false, nullptr) == DrafterKind::Block && !chat.probing,
              "W7 short-ctx chat: conversational blocks (~55% acc) do not prematurely probe MTP at round 4");
        for (int i = 0; i < chat.kMinDwell - chat.kFastProseDwell; ++i)
            chat.observe_round(chat.choose(1, false, nullptr), 3 + i % 2, 5, 24.0, false, 6);
        check(chat.choose(1, false, nullptr) == DrafterKind::Mtp && chat.probing,
              "W7 short-ctx chat: borderline <=58% acc chat probes MTP cleanly at kMinDwell");
        for (int i = 0; i < chat.kProbeLen; ++i)
            chat.observe_round(chat.choose(1, false, nullptr), 3 + i % 2, 5, i ? 17.0 : 250.0, false, 6, i == 0);
        check(chat.active == DrafterKind::Mtp && !chat.probing,
              "W7 short-ctx chat: steady MTP win survives deferred flush spike");
    }
}

}  // namespace

int main() {
    test_vocab_json_parsing();
    test_gate2_think_tag_tracker();
    test_gate1_concurrency_arbiter();
    test_gate3_ewma_hysteresis_and_rollback();
    test_reproducible_deterministic_mode();
    test_zero_tax_deferred_tap_ring();
    test_end_to_end_regime_lifecycle();
    test_wave3_struct_series_lock();
    test_wave3_3way_long_ctx_and_fast_repro();
    test_wave4_arbiter_v4();
    test_file_block_rows();
    test_block_selection();
    test_dflash2_regimes();
    test_rate_lead();
    test_plain_solo_by_yield();
    test_plain_c2_noise();
    test_wave7_hybrid_arbiter();
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

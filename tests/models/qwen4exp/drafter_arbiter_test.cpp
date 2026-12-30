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
#include "models/qwen4exp/serve/drafter_arbiter.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using basalt::core::DeferredTapRingMeta;
using basalt::models::qwen4exp::serve::ConcurrencyArbiter;
using basalt::models::qwen4exp::serve::DrafterCaps;
using basalt::models::qwen4exp::serve::DrafterKind;
using basalt::models::qwen4exp::serve::is_block_drafter;
using basalt::models::qwen4exp::serve::parse_think_tags_from_vocab_json;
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
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

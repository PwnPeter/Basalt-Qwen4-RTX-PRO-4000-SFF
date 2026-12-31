// src/models/qwen4exp/serve/drafter_arbiter.hpp - zero-tax 3-gate adaptive multi-regime drafter arbiter
// switching losslessly between block speculation (`dmtp` / `dflash2`) and native `MTP` per slot and concurrency.
//
// Host-only header (zero CUDA dependencies) so CPU unit tests exercise all 3 gates, EWMA hysteresis, probing,
// rollback, deterministic `--reproducible` fallback, think-tag tracking (including greedy temp=0), and vocab parsing.
#pragma once

#include "basalt/core/draft_cum.hpp"
#include "basalt/models/qwen4exp/decode/deferred_tap_ring.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace basalt::models::qwen4exp::serve {

/// Drafter regime selected per slot/round:
/// - `Block`: primary block drafter (`dmtp` when loaded, else `dflash2`).
/// - `Mtp`: native `MTP`.
/// - `Dflash2`: explicit plain `DFlash-2` (long contexts: solo text that fills its blocks, and low-entropy C2).
enum class DrafterKind : uint8_t { Block, Mtp, Dflash2 };

inline constexpr bool is_block_drafter(DrafterKind k) { return k != DrafterKind::Mtp; }

/// File-backed SSD greedy window tail pricing: waits for two warm widths before fitting the latency slope so
/// expensive SSD misses trim low-confidence block tails without disturbing confident code/struct windows.
inline int file_block_rows(const core::DraftRuleAdapt& history, const float* confidence, int rows) {
    if (rows <= 2 || rows > core::kDraftRuleMax + 1) return rows;
    int widths = 0;
    for (int t = 2; t <= core::kDraftRuleMax + 1; ++t)
        if (history.n[t] >= 1.0) ++widths;
    if (widths < 2) return rows;
    core::DraftRule rule;
    history.fill(rule);
    return std::max(2, core::DraftRuleAdapt::window(rule, confidence, rows - 1, rows));
}

/// Loaded drafter capabilities configured once at serving startup.
struct DrafterCaps {
    bool has_dflash2 = false;
    bool has_dmtp = true;
    bool has_mtp = true;
    bool plain() const { return has_dflash2 && !has_dmtp; }   ///< plain DFlash-2 is the block drafter
};

/// Token IDs for `<think>`/`</think>` and `[THINK]`/`[/THINK]` extracted once at startup from `tokenizer/vocab.json`.
struct ThinkTagConfig {
    int32_t open_id = -1;
    int32_t close_id = -1;
    int32_t alt_open_id = -1;
    int32_t alt_close_id = -1;
    int32_t open_seq[4] = {-1, -1, -1, -1};
    int32_t close_seq[4] = {-1, -1, -1, -1};
    int open_n = 0;
    int close_n = 0;

    bool any() const {
        return open_id >= 0 || close_id >= 0 || alt_open_id >= 0 || alt_close_id >= 0 || open_n > 0 || close_n > 0;
    }
};

/// Lightweight scan of `tokenizer/vocab.json` (`{"token": id, ...}`) to locate single-token thinking delimiters
/// (`<think>`, `</think>`, `[THINK]`, `[/THINK]`) without requiring `--grammar` or a full tokenizer instance.
inline bool parse_think_tags_from_vocab_json(std::string_view json, int64_t n_vocab, ThinkTagConfig& out) {
    out = ThinkTagConfig{};
    size_t i = 0;
    const auto skip_ws = [&] {
        while (i < json.size() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\r' || json[i] == '\n')) ++i;
    };
    const auto read_str = [&](std::string& dst) -> bool {
        skip_ws();
        if (i >= json.size() || json[i] != '"') return false;
        ++i;
        dst.clear();
        while (i < json.size()) {
            const char c = json[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= json.size()) return false;
                const char e = json[i++];
                switch (e) {
                    case '"': case '\\': case '/': dst.push_back(e); break;
                    case 'b': dst.push_back('\b'); break;
                    case 'f': dst.push_back('\f'); break;
                    case 'n': dst.push_back('\n'); break;
                    case 'r': dst.push_back('\r'); break;
                    case 't': dst.push_back('\t'); break;
                    case 'u':
                        if (i + 4 > json.size()) return false;
                        // Consume 4 hex digits; none of the ASCII think tags require non-ASCII decoding.
                        i += 4;
                        dst.push_back('?');
                        break;
                    default: dst.push_back(e); break;
                }
            } else {
                dst.push_back(c);
            }
        }
        return false;
    };
    const auto read_int = [&](int64_t& val) -> bool {
        skip_ws();
        if (i >= json.size()) return false;
        bool neg = false;
        if (json[i] == '-') { neg = true; ++i; }
        if (i >= json.size() || json[i] < '0' || json[i] > '9') return false;
        uint64_t acc = 0;
        while (i < json.size() && json[i] >= '0' && json[i] <= '9') {
            acc = acc * 10u + (uint64_t) (json[i] - '0');
            ++i;
        }
        val = neg ? -(int64_t) acc : (int64_t) acc;
        return true;
    };

    skip_ws();
    if (i >= json.size() || json[i] != '{') return false;
    ++i;
    skip_ws();
    if (i < json.size() && json[i] == '}') return true;
    std::string key;
    for (;;) {
        if (!read_str(key)) return false;
        skip_ws();
        if (i >= json.size() || json[i] != ':') return false;
        ++i;
        int64_t id = -1;
        if (!read_int(id)) return false;
        if (id >= 0 && (n_vocab <= 0 || id < n_vocab)) {
            if (key == "<think>") out.open_id = (int32_t) id;
            else if (key == "</think>") out.close_id = (int32_t) id;
            else if (key == "[THINK]") out.alt_open_id = (int32_t) id;
            else if (key == "[/THINK]") out.alt_close_id = (int32_t) id;
        }
        skip_ws();
        if (i < json.size() && json[i] == ',') { ++i; continue; }
        if (i < json.size() && json[i] == '}') return true;
        return false;
    }
}

/// Decoupled thinking-block tracker (works independently of `PhaseSampler::think_temperature`, including `temp=0`
/// greedy decoding). Tracks both single-token special IDs (`<think>`/`</think>`, `[THINK]`/`[/THINK]`) and optional
/// multi-token sequences up to 4 tokens long.
struct ThinkTagTracker {
    int32_t open_id = -1, close_id = -1;
    int32_t alt_open_id = -1, alt_close_id = -1;
    int32_t open_seq[4] = {-1, -1, -1, -1};
    int32_t close_seq[4] = {-1, -1, -1, -1};
    int open_n = 0, close_n = 0, open_m = 0, close_m = 0;
    bool in_think = false;

    void configure(const ThinkTagConfig& cfg) {
        open_id = cfg.open_id;
        close_id = cfg.close_id;
        alt_open_id = cfg.alt_open_id;
        alt_close_id = cfg.alt_close_id;
        open_n = std::clamp(cfg.open_n, 0, 4);
        close_n = std::clamp(cfg.close_n, 0, 4);
        for (int i = 0; i < 4; ++i) {
            open_seq[i] = i < open_n ? cfg.open_seq[i] : -1;
            close_seq[i] = i < close_n ? cfg.close_seq[i] : -1;
        }
        reset();
    }

    void configure_seq(const int32_t* o_seq, int on, const int32_t* c_seq, int cn) {
        open_n = (o_seq && on > 0) ? std::min(on, 4) : 0;
        close_n = (c_seq && cn > 0) ? std::min(cn, 4) : 0;
        for (int i = 0; i < 4; ++i) {
            open_seq[i] = i < open_n ? o_seq[i] : -1;
            close_seq[i] = i < close_n ? c_seq[i] : -1;
        }
        open_m = close_m = 0;
    }

    void reset() {
        in_think = false;
        open_m = 0;
        close_m = 0;
    }

    void seed_from_prompt(const int32_t* toks, int64_t n) {
        reset();
        if (toks == nullptr || n <= 0) return;
        for (int64_t i = 0; i < n; ++i) step(toks[i]);
    }

    /// Observes `n` accepted tokens; returns true iff `in_think` changed state.
    bool observe(const int32_t* toks, int n) {
        if (toks == nullptr || n <= 0) return false;
        const bool before = in_think;
        for (int i = 0; i < n; ++i) step(toks[i]);
        return in_think != before;
    }

private:
    static bool advance_seq(int32_t tok, const int32_t* seq, int len, int& matched) {
        if (len <= 0) return false;
        if (tok == seq[matched]) {
            if (++matched == len) {
                matched = 0;
                return true;
            }
            return false;
        }
        // Fallback prefix match for repeated leading tokens (up to length 4).
        while (matched > 0) {
            --matched;
            bool ok = (seq[matched] == tok);
            for (int k = 0; ok && k < matched; ++k) ok = (seq[k] == seq[k + 1]);
            if (ok) {
                ++matched;
                return false;
            }
        }
        matched = (tok == seq[0]) ? 1 : 0;
        return false;
    }

    void step(int32_t tok) {
        if (!in_think) {
            const bool hit_single = (open_id >= 0 && tok == open_id) || (alt_open_id >= 0 && tok == alt_open_id);
            const bool hit_seq = advance_seq(tok, open_seq, open_n, open_m);
            if (hit_single || hit_seq) {
                in_think = true;
                open_m = close_m = 0;
            }
        } else {
            const bool hit_single = (close_id >= 0 && tok == close_id) || (alt_close_id >= 0 && tok == alt_close_id);
            const bool hit_seq = advance_seq(tok, close_seq, close_n, close_m);
            if (hit_single || hit_seq) {
                in_think = false;
                open_m = close_m = 0;
            }
        }
    }
};

/// Probe rate accumulator that skips the cold first transition/flush round of a probe or initial solo warmup.
struct ProbeRate {
    int kept = 0;
    double ms = 0.0;
    int rounds = 0;

    double sample(bool first, int tokens, double elapsed) {
        if (first) {
            *this = {};
            return 0.0;
        }
        kept += tokens;
        ms += elapsed;
        ++rounds;
        return kept / ms;
    }
};

/// A productive plain DFlash-2 block amortizes verification over the anchor plus at least three drafts.
inline constexpr int kProductiveBlock = 4;

/// Running estimate of log(MTP rate / block rate) on text that does not fill blocks. Kept tokens scatter widely from round to
/// round, so the few rounds of one probe prove little: a comparison counts by its own noise against what is already known, and
/// only the pooled lead moves a drafter. It outlives a request (it describes the machine and the drafters, not the text).
struct RateLead {
    static constexpr double kMargin = 0.02;       // MTP has to lead by this much; a tie goes back to the block
    static constexpr double kPriorVar = 0.01;     // the two rates usually lie within a tenth of each other
    static constexpr double kDriftVar = 0.0005;   // between two probes, so old evidence fades
    double mean = 0.0;                            // starts at what is assumed before the first probe
    double var = kPriorVar;

    void observe(double mtp_rate, double block_rate, double noise_var) {
        if (!(mtp_rate > 0.0 && block_rate > 0.0)) return;
        var += kDriftVar;
        const double gain = var / (var + std::max(0.0, noise_var));
        mean += gain * (std::log(mtp_rate / block_rate) - mean);
        var *= 1.0 - gain;
    }
    bool moves_to(DrafterKind k) const { return k == DrafterKind::Mtp ? mean > kMargin : mean < 0.0; }
};

/// Rolling mean of the tokens a drafter's rounds keep, and how far the rounds scatter around it (relative variance).
inline void observe_yield(double& mean, double& scatter, double kept, double alpha) {
    if (mean > 0.0) scatter += alpha * ((kept / mean - 1.0) * (kept / mean - 1.0) - scatter);
    mean = mean == 0.0 ? kept : (1.0 - alpha) * mean + alpha * kept;
}

/// Engine-level Gate 1 concurrency + 3-way long-context arbiter v4 (calibrated on live 60W RTX PRO 4000 EXACT_512):
/// - `C >= 4`: forces native `MTP` unconditionally.
/// - `C == 2 && max_ctx_pos >= 32768` (`2x75K`):
///   - inside `<think>` OR sustained high-entropy (`min_acc <= 0.50`) -> native `MTP` (`314.9` vs `dmtp` `271.2`);
///   - else if plain `DFlash-2` is available (`caps.has_dflash2`) -> `DrafterKind::Dflash2` (`333.3 tok/s`);
///   - else (`dmtp + mtp` pack) -> native `MTP` (`314.9` vs `dmtp` `271.2`).
/// - `C >= 3 && max_ctx_pos >= 32768`: native `MTP`.
/// - `C = 2..3 && max_ctx_pos < 32768` (short C2/C3): keeps productive plain DFlash-2 C2 (`block_kept >= 4`) on `Block`
///   without MTP excursions, excludes transition/flush spikes via `ProbeRate` & `skip_timing`, and applies exponential
///   probe backoff (`64 -> 128 -> 256`) on dominant/repeated wins; plain packs switch by the pooled `RateLead`.
/// - `--reproducible`: deterministic policy matching the live-silicon rules above.
struct ConcurrencyArbiter {
    static constexpr double kAlpha = 0.18;
    static constexpr double kSwitchMargin = 1.03;       // +3% aggregate tok/ms hysteresis
    static constexpr double kDominantMargin = 1.15;     // +15% clear lead enables exponential probe backoff
    static constexpr int kProbeLen = 4;
    static constexpr int kProbeEvery = 64;
    static constexpr int kMaxProbeEvery = 256;
    static constexpr int64_t kLongCtxConcurrent = 32768;
    static constexpr double kLongCtxHighEntropyAcc = 0.50;

    enum class Phase : uint8_t { ProbeBlock, ProbeMtp, Locked, ProbeAlt };

    struct Bucket {
        Phase phase = Phase::ProbeBlock;
        DrafterKind locked = DrafterKind::Block;
        DrafterKind alt = DrafterKind::Mtp;
        double block_tok_ms = 0.0;
        double mtp_tok_ms = 0.0;
        double block_kept = 0.0;
        double yield[2] = {}, scatter = 0.0;   // rolling kept tokens per slot and round (block, MTP) and their scatter
        RateLead lead{-0.05};   // concurrent slots lean to the block
        ProbeRate probe;
        int left = kProbeLen;
        int since_probe = 0;
        int probe_interval = kProbeEvery;
        int lost = 0;
        int64_t switches = 0;
        int64_t rollbacks = 0;
    };

    Bucket buckets[2]{};   // index 0 -> C=2, index 1 -> C=3
    DrafterCaps caps_{};

    void configure(DrafterCaps caps) { caps_ = caps; }
    DrafterCaps caps() const { return caps_; }

    void reset() {
        buckets[0] = Bucket{};
        buckets[1] = Bucket{};
    }

    DrafterKind choose_long_ctx(int active_slots, bool any_think, double min_acc) const {
        if (active_slots == 2 && !any_think && min_acc > kLongCtxHighEntropyAcc && caps_.has_dflash2)
            return DrafterKind::Dflash2;
        return DrafterKind::Mtp;
    }

    DrafterKind choose(int active_slots, bool reproducible, int64_t max_ctx_pos = 0, bool any_think = false,
                       double min_acc = 1.0) const {
        if (active_slots >= 4) return DrafterKind::Mtp;
        if (active_slots < 2) return DrafterKind::Block;
        if (max_ctx_pos >= kLongCtxConcurrent) return choose_long_ctx(active_slots, any_think, min_acc);
        if (reproducible) return DrafterKind::Block;
        const Bucket& b = buckets[active_slots - 2];
        switch (b.phase) {
            case Phase::ProbeBlock: return DrafterKind::Block;
            case Phase::ProbeMtp: return DrafterKind::Mtp;
            case Phase::ProbeAlt: return b.alt;
            case Phase::Locked: return b.locked;
        }
        return DrafterKind::Block;
    }

    void observe(int active_slots, DrafterKind used, int total_kept, double round_ms, bool reproducible,
                 int64_t max_ctx_pos = 0, bool skip_timing = false) {
        if (reproducible || active_slots < 2 || active_slots > 3 || max_ctx_pos >= kLongCtxConcurrent) return;
        if (total_kept <= 0) return;
        const bool valid_ms = !skip_timing && (round_ms > 0.0 && round_ms <= 2000.0);
        if (!skip_timing && !valid_ms) return;
        Bucket& b = buckets[active_slots - 2];
        const DrafterKind norm_used = is_block_drafter(used) ? DrafterKind::Block : DrafterKind::Mtp;
        if (norm_used != choose(active_slots, false)) return;

        double& rate = (norm_used == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
        observe_yield(b.yield[norm_used == DrafterKind::Mtp], b.scatter, (double) total_kept / active_slots, kAlpha);
        if (b.phase == Phase::Locked) {
            if (valid_ms) {
                const double cur = (double) total_kept / round_ms;
                rate = (rate == 0.0) ? cur : (1.0 - kAlpha) * rate + kAlpha * cur;
            }
        } else {
            if (b.left == kProbeLen) {
                (void) b.probe.sample(true, total_kept, round_ms);
            } else if (valid_ms) {
                rate = b.probe.sample(false, total_kept, round_ms);
            }
        }

        const bool plain_c2 = active_slots == 2 && caps_.plain();
        // Whether the probe that just ended moves the slots to `k`: on plain packs by the pooled lead, the other side's rate
        // scattering by `base` of a round; elsewhere when it won the timing.
        const auto wins = [&](DrafterKind k, bool timed_win, double base) {
            if (!caps_.plain()) return timed_win;
            if (b.probe.rounds > 0) b.lead.observe(b.mtp_tok_ms, b.block_tok_ms, b.scatter * (1.0 / b.probe.rounds + base));
            const double want_r = (k == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
            const double other_r = (k == DrafterKind::Mtp) ? b.block_tok_ms : b.mtp_tok_ms;
            return b.probe.rounds > 0 && want_r > other_r && b.lead.moves_to(k);
        };
        if (b.phase == Phase::ProbeBlock) {
            if (--b.left <= 0) {
                b.block_kept = b.probe.rounds > 0 ? (double) b.probe.kept / (double) (b.probe.rounds * active_slots)
                                                  : (double) total_kept / (double) active_slots;
                const bool productive = plain_c2 && b.block_kept >= kProductiveBlock;
                b.phase = productive ? Phase::Locked : Phase::ProbeMtp;
                b.left = kProbeLen;
                b.probe = {};
            }
        } else if (b.phase == Phase::ProbeMtp) {
            if (--b.left <= 0) {
                b.phase = Phase::Locked;
                b.since_probe = 0;
                const bool mtp_leads = b.block_tok_ms > 0.0 && b.mtp_tok_ms >= b.block_tok_ms * kSwitchMargin;
                b.locked = wins(DrafterKind::Mtp, mtp_leads, 1.0 / (kProbeLen - 1)) ? DrafterKind::Mtp : DrafterKind::Block;
                b.probe = {};
                const double win_r = (b.locked == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
                const double lose_r = (b.locked == DrafterKind::Mtp) ? b.block_tok_ms : b.mtp_tok_ms;
                b.probe_interval = (caps_.has_dflash2 && lose_r > 0.0 && win_r >= lose_r * kDominantMargin)
                                       ? std::min(kMaxProbeEvery, kProbeEvery * 2)
                                       : kProbeEvery;
                b.lost = 0;
            }
        } else if (b.phase == Phase::ProbeAlt) {
            if (--b.left <= 0) {
                b.phase = Phase::Locked;
                b.since_probe = 0;
                const double alt_rate = (b.alt == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
                const double cur_rate = (b.locked == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
                const bool moved = wins(b.alt, alt_rate > cur_rate * kSwitchMargin, kAlpha / (2.0 - kAlpha));
                b.probe = {};
                if (moved) {
                    b.locked = b.alt;
                    b.probe_interval = kProbeEvery;
                    b.lost = 0;
                    ++b.switches;
                } else {
                    ++b.lost;
                    const bool dom = alt_rate > 0.0 && cur_rate >= alt_rate * (caps_.has_dflash2 ? kDominantMargin : 1.25);
                    if (dom || b.lost >= 2)
                        b.probe_interval = std::min(kMaxProbeEvery, b.probe_interval * 2);
                    ++b.rollbacks;
                }
            }
        } else {   // Phase::Locked
            if (norm_used == DrafterKind::Block) {
                const double per_slot = (double) total_kept / (double) active_slots;
                b.block_kept = (b.block_kept == 0.0) ? per_slot : (1.0 - kAlpha) * b.block_kept + kAlpha * per_slot;
            }
            b.since_probe = std::min(b.since_probe + 1, b.probe_interval);
            const bool productive = plain_c2 && b.locked == DrafterKind::Block && b.block_kept >= kProductiveBlock;
            if (b.since_probe >= b.probe_interval && !productive) {
                b.phase = Phase::ProbeAlt;
                b.alt = (b.locked == DrafterKind::Mtp) ? DrafterKind::Block : DrafterKind::Mtp;
                b.left = kProbeLen;
                b.probe = {};
            }
        }
    }

    double mtp_vs_block_ratio(int active_slots) const {
        if (active_slots < 2 || active_slots > 3) return active_slots >= 4 ? 2.0 : 1.0;
        const Bucket& b = buckets[active_slots - 2];
        if (b.mtp_tok_ms > 0.0 && b.block_tok_ms > 0.0) return b.mtp_tok_ms / b.block_tok_ms;
        return 1.0;
    }
};

/// Per-slot 3-gate adaptive drafter state machine v4 (`< 20 ns`/round):
/// 1. Gate 1 (Concurrency + 3-Way Long-Ctx): `C >= 4 -> Mtp`; `C == 2 && ctx >= 32K -> Dflash2` when plain DFlash-2
///    is loaded and `!think && !high_entropy` (`text_acc` 24-round mean with MTP recovery), else `Mtp`; short `C = 2..3`
///    delegated to `ConcurrencyArbiter`.
/// 2. Gate 2 (Reasoning): inside `<think>`/`[THINK]` -> `Mtp`; on `</think>`/`[/THINK]` -> immediate `Block`.
/// 3. Gate 3 (Fast 4-Round Prose Entry + Zero-Overhead Struct & Productive Block Lock + Rolling EWMA w/ Backoff):
///    - Clearly prose (`block_acc <= 0.48`) enters MTP probe/switch at round `4` (`kFastProseDwell = 4`), excluding
///      cold graph-capture and switch/flush rounds via `ProbeRate` + `skip_timing`.
///    - Repeating series (`T = 16/24/32`, `acc >= 0.85`), sustained `struct`/code (`acc >= 0.85` for `6` rounds), and
///      productive plain `DFlash-2` blocks (`block_kept >= 4` & `block_acc > 0.54`) hold `Block` with 0 MTP probes.
///    - Borderline workloads keep bidirectional rolling EWMA (`+5%` hysteresis, `kMinDwell = 8`, exponential probe
///      backoff `32 -> 64 -> 128 -> 256` with instant shift reset, copied-window & shared-round isolation, and bounded
///      anchor-only empty probes).
///    - Plain DFlash-2 packs go by yield at any context length: text that keeps fewer than `kThinBlock` tokens a block runs
///      on `Mtp` while the pooled `RateLead` favors it, text that keeps `kProductiveBlock` there comes back, and a probe
///      only feeds the lead.
struct SlotArbiter {
    static constexpr double kAlpha = 0.18;          // EWMA smoothing
    static constexpr double kSwitchMargin = 1.05;   // +5% net tok/ms hysteresis
    static constexpr double kDominantMargin = 1.12; // +12% clear lead enables exponential probe backoff
    static constexpr int kMinDwell = 8;             // min rounds before general EWMA flip
    static constexpr int kFastProseDwell = 4;       // fast 4-round prose-to-MTP entry
    static constexpr double kFastProseAcc = 0.48;   // clear prose EWMA threshold at round 4 (true acc <= ~0.38)
    static constexpr int kProbeEvery = 32;          // initial re-probe interval
    static constexpr int kMaxProbeEvery = 256;      // max exponential-backoff probe interval
    static constexpr int kProbeLen = 4;             // probe window length
    static constexpr int kKeptRounds = 24;          // rounds covered by long-context text acceptance mean
    static constexpr int kTextPrior = 8;            // initial prior weight for text_acc

    // Zero-overhead struct series lock (`T=16/24/32` or sustained >= 0.85 acceptance [6/7 on DFlash-2] outside <think>)
    static constexpr int kStructSeriesMinRows = 16;
    static constexpr double kStructSeriesAcc = 0.85;
    static constexpr double kStructLockAcc = 0.85;
    static constexpr int kStructLockDwell = 6;
    static constexpr double kStructUnlockAcc = 0.72;

    // Live early-probe triggers (bidirectional: works whether Block wins code [RTX] or MTP wins code [GB10])
    static constexpr double kLowAccInitProbe = 0.58;
    static constexpr double kHighAccInitProbe = 0.72;
    static constexpr double kAccShiftTrigger = 0.15;
    static constexpr double kThinBlock = 3.0;           // below this yield a short-ctx plain block no longer carries itself
    static constexpr double kLongCtxThinBlock = 4.5;    // long-ctx (>= 32K) plain DFlash-2 below 4.5 kept/round yields to MTP
    static constexpr int kLongCtxReturnBlock = 5;       // +0.5 tok hysteresis before returning to slow long-ctx DFlash-2
    // Deterministic --reproducible thresholds (calibrated to 60W RTX PRO 4000: MTP wins low-acc prose, Block wins code)
    static constexpr double kReproProseToMtpAcc = 0.54;
    static constexpr double kReproCodeToBlockAcc = 0.68;

    DrafterKind active = DrafterKind::Block;
    DrafterKind probe_kind = DrafterKind::Block;
    DrafterCaps caps_{};
    ThinkTagTracker think;
    double block_tok_ms = 0.0, mtp_tok_ms = 0.0;
    double block_acc = 0.60, mtp_acc = 0.60;
    double settled_acc = 0.60;
    double text_acc = 0.60;                         // 24-round block acceptance mean for 2x75K long-context rule
    int text_n = kTextPrior, text_away = 0;         // resets after kProbeEvery rounds on MTP so 2x75K can recover
    double block_kept = 0.0, mtp_kept = 0.0;        // EWMA of kept tokens per solo round of each drafter
    int wide_blocks = 0;                            // consecutive blocks offered enough drafts to judge full-width yield
    double scatter = 0.0;                           // how far single rounds lie from it (relative variance)
    RateLead lead[2] = {{0.015}, {0.15}};           // short contexts start near a tie, long ones lean to MTP; reset() keeps them
    bool long_ctx = false;
    ProbeRate probe;
    int dwell = 0, since_probe = 0, probe_left = 0;
    int probe_interval = kProbeEvery;
    int struct_streak = 0;
    bool probing = false;
    bool last_think = false;
    bool struct_locked = false;

    int64_t switches = 0;
    int64_t probes = 0;
    int64_t rollbacks = 0;
    int64_t block_rounds = 0;
    int64_t mtp_rounds = 0;
    int64_t struct_lock_rounds = 0;

    void configure_think(const ThinkTagConfig& cfg) { think.configure(cfg); }
    void configure_caps(DrafterCaps caps) { caps_ = caps; }

    void reset() {
        active = DrafterKind::Block;
        probe_kind = DrafterKind::Block;
        think.reset();
        block_tok_ms = 0.0;
        mtp_tok_ms = 0.0;
        block_acc = 0.60;
        mtp_acc = 0.60;
        settled_acc = 0.60;
        text_acc = 0.60;
        text_n = kTextPrior;
        text_away = 0;
        block_kept = mtp_kept = scatter = 0.0;
        wide_blocks = 0;
        long_ctx = false;
        probe = {};
        dwell = 0;
        since_probe = 0;
        probe_left = 0;
        probe_interval = kProbeEvery;
        struct_streak = 0;
        probing = false;
        last_think = false;
        struct_locked = false;
        switches = probes = rollbacks = block_rounds = mtp_rounds = struct_lock_rounds = 0;
    }

    void seed_from_prompt(const int32_t* toks, int64_t n) {
        reset();
        think.seed_from_prompt(toks, n);
        last_think = think.in_think;
        if (think.in_think) active = DrafterKind::Mtp;
    }

    /// Tracks accepted tokens for Gate 2 (`<think>`/`</think>`, `[THINK]`/`[/THINK]`). Returns true on regime flip.
    bool observe_tokens(const int32_t* toks, int n) {
        if (!think.observe(toks, n)) return false;
        last_think = think.in_think;
        probing = false;
        probe_left = 0;
        probe = {};
        dwell = 0;
        since_probe = 0;
        probe_interval = kProbeEvery;
        struct_locked = false;
        struct_streak = 0;
        const DrafterKind want = think.in_think ? DrafterKind::Mtp : DrafterKind::Block;
        if (active != want) {
            active = want;
            if (active == DrafterKind::Mtp) mtp_kept = 0.0;
            else block_kept = 0.0;
            wide_blocks = 0;
            settled_acc = (active == DrafterKind::Mtp) ? mtp_acc : block_acc;
            ++switches;
            return true;
        }
        return false;
    }

    /// Multi-round block acceptance mean for the long-context C2 rule: resists brief hard passages and recovers after
    /// `kProbeEvery` rounds on MTP instead of locking permanently on MTP.
    double current_acc() const { return text_acc; }

    void observe_round(DrafterKind used, int kept, int offered, double round_ms, bool reproducible,
                       int window_rows = 0, bool skip_timing = false, bool concurrent = false) {
        const DrafterKind norm_used = is_block_drafter(used) ? DrafterKind::Block : DrafterKind::Mtp;
        if (norm_used == DrafterKind::Mtp) ++mtp_rounds;
        else ++block_rounds;

        const bool wide_series = (window_rows >= kStructSeriesMinRows) && (window_rows > 1);
        const bool copied = (offered == 0) && (window_rows > 1);   // suffix-draft copied rows: no drafter's timing
        const double round_acc =
            offered > 0
                ? std::clamp((double) std::max(0, kept - 1) / (double) offered, 0.0, 1.0)
                : (wide_series ? std::clamp((double) std::max(0, kept - 1) / (double) (window_rows - 1), 0.0, 1.0)
                               : -1.0);
        if (round_acc >= 0.0) {
            double& cur_acc = (norm_used == DrafterKind::Mtp) ? mtp_acc : block_acc;
            cur_acc = (1.0 - kAlpha) * cur_acc + kAlpha * round_acc;
        }
        if (norm_used == DrafterKind::Mtp) {
            if (++text_away == kProbeEvery) {
                text_acc = 0.60;
                text_n = kTextPrior;
            }
        } else {
            text_away = 0;
            if (round_acc >= 0.0) {
                text_n = std::min(text_n + 1, kKeptRounds);
                text_acc += (round_acc - text_acc) / text_n;
            }
        }

        // Shared batch rounds time no single slot; only ConcurrencyArbiter prices them.
        if (concurrent) return;

        // Anchor-only windows outside a probe carry no drafter timing; during a probe they still count against probe_left
        // without fabricating acceptance.
        const bool empty_probe = probing && norm_used == probe_kind && window_rows == 1;
        if (window_rows == 1 && !empty_probe && !wide_series) return;

        if (!copied && kept > 0) {
            observe_yield(norm_used == DrafterKind::Mtp ? mtp_kept : block_kept, scatter, (double) kept, kAlpha);
            wide_blocks = norm_used == DrafterKind::Block && offered >= kProductiveBlock ? wide_blocks + 1 : 0;
        }

        const bool valid_ms = !skip_timing && kept > 0 && round_ms > 0.0 && round_ms < 2000.0;
        if (!reproducible && !copied && valid_ms) {
            double& rate = (norm_used == DrafterKind::Mtp) ? mtp_tok_ms : block_tok_ms;
            if (probing && norm_used == probe_kind) {
                if (probe_left == kProbeLen) (void) probe.sample(true, kept, round_ms);
                else rate = probe.sample(false, kept, round_ms);
            } else if (!probing && dwell < kFastProseDwell && probes == 0 && switches == 0) {
                if (dwell == 0) (void) probe.sample(true, kept, round_ms);
                else rate = probe.sample(false, kept, round_ms);
            } else if (!probing) {
                const double r = (double) kept / round_ms;
                rate = (rate == 0.0) ? r : (1.0 - kAlpha) * rate + kAlpha * r;
            }
        } else if (!reproducible && !skip_timing && !wide_series && !copied && !empty_probe) {
            return;
        }

        // Gate 2 overrides Gate 3 probing and struct series lock while inside a reasoning block.
        if (think.in_think) {
            probing = false;
            probe_left = 0;
            probe = {};
            struct_locked = false;
            struct_streak = 0;
            return;
        }

        // Zero-overhead struct series lock (`T=16/24/32` or sustained >= 0.85 acceptance on Block).
        if (norm_used == DrafterKind::Block) {
            if (wide_series && round_acc >= kStructSeriesAcc) {
                active = DrafterKind::Block;
                struct_locked = true;
                struct_streak = kStructLockDwell;
                block_acc = std::max(block_acc, round_acc);
                probing = false;
                probe_left = 0;
                probe = {};
                since_probe = 0;
            } else if (round_acc >= kStructLockAcc) {
                ++struct_streak;
                if (!probing && is_block_drafter(active) && struct_streak >= kStructLockDwell) {
                    struct_locked = true;
                    block_acc = std::max(block_acc, kStructLockAcc);
                    since_probe = 0;
                }
            } else if (round_acc >= 0.0 && round_acc < kStructUnlockAcc) {
                struct_streak = 0;
            }
            if (struct_locked && block_acc < kStructUnlockAcc) {
                struct_locked = false;
                struct_streak = 0;
            }
            if (struct_locked) ++struct_lock_rounds;
        }

        if (probing && norm_used == probe_kind) {
            if (!copied && --probe_left <= 0) {
                const int timed = probe.rounds;
                probing = false;
                probe = {};
                since_probe = 0;
                dwell = 0;
                const double probe_rate = (probe_kind == DrafterKind::Mtp) ? mtp_tok_ms : block_tok_ms;
                const double active_rate = (active == DrafterKind::Mtp) ? mtp_tok_ms : block_tok_ms;
                bool wins = timed > 0 && probe_rate > active_rate * kSwitchMargin;
                if (caps_.plain()) {
                    const double thin_cut = long_ctx ? kLongCtxThinBlock : kThinBlock;
                    const double active_kept = (active == DrafterKind::Mtp) ? mtp_kept : block_kept;
                    const bool in_thin = (active_kept <= 0.0) || (active_kept < thin_cut);
                    if (in_thin) {
                        if (timed > 0)
                            lead[long_ctx].observe(mtp_tok_ms, block_tok_ms,
                                                   scatter * (1.0 / timed + kAlpha / (2.0 - kAlpha)));
                        wins = timed > 0 && probe_rate > active_rate && lead[long_ctx].moves_to(probe_kind);
                    } else {
                        // Outside thin text (e.g. Conversational keeping 3..4 tok/round), judge the probe by live
                        // throughput margin so stale thin-prose `lead[0]` cannot switch to a slower drafter.
                        wins = timed > 0 && probe_rate > active_rate * kSwitchMargin;
                    }
                }
                if (!reproducible && active_rate > 0.0 && wins) {
                    active = probe_kind;
                    if (active == DrafterKind::Mtp) mtp_kept = 0.0;
                    else block_kept = 0.0;
                    probe_interval = kProbeEvery;
                    ++switches;
                } else {
                    if (caps_.plain() || (probe_rate > 0.0 && active_rate >= probe_rate * kDominantMargin))
                        probe_interval = std::min(kMaxProbeEvery, probe_interval * 2);
                    ++rollbacks;
                }
                settled_acc = (active == DrafterKind::Mtp) ? mtp_acc : block_acc;
            }
        } else if (!probing) {
            ++dwell;
            ++since_probe;
            if (caps_.plain() && !long_ctx && active == DrafterKind::Mtp && mtp_kept > 0.0 && mtp_kept < kThinBlock)
                settled_acc = std::min(settled_acc, mtp_acc);
        }
    }

    DrafterKind choose(int active_slots, bool reproducible, double batch_mtp_vs_block_ratio, int64_t max_ctx_pos = 0,
                       bool any_think = false, double min_acc = 1.0) {
        // Gate 1: Concurrency & 3-way long-context concurrent override
        if (active_slots >= 4) return DrafterKind::Mtp;
        if (active_slots >= 2) {
            if (max_ctx_pos >= ConcurrencyArbiter::kLongCtxConcurrent) {
                const bool eff_think = any_think || think.in_think;
                const double eff_acc = std::min(min_acc, current_acc());
                if (active_slots == 2 && !eff_think && eff_acc > ConcurrencyArbiter::kLongCtxHighEntropyAcc &&
                    caps_.has_dflash2)
                    return DrafterKind::Dflash2;
                return DrafterKind::Mtp;
            }
            if (reproducible) return DrafterKind::Block;
            return batch_mtp_vs_block_ratio >= ConcurrencyArbiter::kSwitchMargin ? DrafterKind::Mtp : DrafterKind::Block;
        }
        return choose_solo(reproducible, max_ctx_pos);
    }

    DrafterKind choose(int active_slots, bool reproducible, const ConcurrencyArbiter* conc, int64_t max_ctx_pos = 0,
                       bool any_think = false, double min_acc = 1.0) {
        // Gate 1: Concurrency & 3-way long-context concurrent override
        if (active_slots >= 4) return DrafterKind::Mtp;
        if (active_slots >= 2) {
            const bool eff_think = any_think || think.in_think;
            const double eff_acc = std::min(min_acc, current_acc());
            if (conc != nullptr) return conc->choose(active_slots, reproducible, max_ctx_pos, eff_think, eff_acc);
            if (max_ctx_pos >= ConcurrencyArbiter::kLongCtxConcurrent) {
                if (active_slots == 2 && !eff_think && eff_acc > ConcurrencyArbiter::kLongCtxHighEntropyAcc &&
                    caps_.has_dflash2)
                    return DrafterKind::Dflash2;
                return DrafterKind::Mtp;
            }
            return DrafterKind::Block;
        }
        return choose_solo(reproducible, max_ctx_pos);
    }

private:
    DrafterKind start_probe(DrafterKind alt) {
        probing = true;
        probe_kind = alt;
        probe_left = kProbeLen;
        probe = {};
        ++probes;
        return probe_kind;
    }

    /// Leaves for `k` without a probe.
    void move_to(DrafterKind k) {
        active = k;
        if (k == DrafterKind::Mtp) mtp_kept = 0.0;
        else block_kept = 0.0;
        wide_blocks = 0;
        dwell = 0;
        since_probe = 0;
        settled_acc = (k == DrafterKind::Mtp) ? mtp_acc : block_acc;
        ++switches;
    }

    DrafterKind choose_solo(bool reproducible, int64_t pos) {
        // Gate 2: Reasoning block
        if (think.in_think) return DrafterKind::Mtp;

        long_ctx = pos >= ConcurrencyArbiter::kLongCtxConcurrent;
        const DrafterKind k = choose_answer(reproducible);
        return long_ctx && caps_.plain() && is_block_drafter(k) ? DrafterKind::Dflash2 : k;
    }

    DrafterKind choose_answer(bool reproducible) {
        const bool plain = caps_.plain();
        const double thin_cut = long_ctx ? kLongCtxThinBlock : kThinBlock;
        const int return_cut = long_ctx ? kLongCtxReturnBlock : kProductiveBlock;
        // A capped window says little about a block's potential; full-width offers settle borderline decisions sooner.
        const bool early_wide =
            dwell >= kFastProseDwell && wide_blocks >= kFastProseDwell && block_kept > 0.0 && block_kept < thin_cut &&
            block_acc <= kLowAccInitProbe;
        // Plain DFlash-2 packs: text that fills blocks belongs to the block drafter, thin text to the one the pooled
        // lead favors. Both moves take zero probes, with a +0.5 tok hysteresis band at >= 32K (4.5 -> 5.0) plus
        // acceptance confirmation on long-ctx MTP return to prevent 100K C1 ping-pong, and a fast 4-round zero-probe
        // exit when low acceptance or full-width long-ctx blocks align with a learned MTP lead.
        if (plain && !probing) {
            const bool prefer_mtp = reproducible ? long_ctx : lead[long_ctx].moves_to(DrafterKind::Mtp);
            const bool fast_thin_exit =
                is_block_drafter(active) && !struct_locked && switches == 0 && dwell >= kFastProseDwell &&
                block_kept > 0.0 && block_kept < thin_cut && prefer_mtp &&
                (block_acc <= kFastProseAcc || (long_ctx && early_wide));
            if (fast_thin_exit) {
                move_to(DrafterKind::Mtp);
            } else if (dwell >= kMinDwell) {
                if (active == DrafterKind::Mtp && mtp_kept >= return_cut &&
                    (!long_ctx || mtp_acc >= kLowAccInitProbe))
                    move_to(DrafterKind::Block);
                else if (is_block_drafter(active) && !struct_locked && block_kept > 0.0 && block_kept < thin_cut &&
                         prefer_mtp)
                    move_to(DrafterKind::Mtp);
            }
        }

        // Zero-overhead struct series lock: stay on Block with 0 periodic probes until <think> or acceptance drops.
        if (struct_locked && is_block_drafter(active)) {
            probing = false;
            probe_left = 0;
            return active;
        }

        // Gate 3: Fast 4-round prose entry + rolling EWMA / deterministic acceptance proxy
        if (reproducible) {
            probing = false;
            probe_left = 0;
            const bool fast_prose =
                is_block_drafter(active) && switches == 0 && dwell >= kFastProseDwell && block_acc <= kFastProseAcc;
            if (fast_prose || (dwell >= kMinDwell && is_block_drafter(active) && block_acc <= kReproProseToMtpAcc))
                move_to(DrafterKind::Mtp);
            else if (!(plain && long_ctx) && dwell >= kMinDwell && active == DrafterKind::Mtp &&
                     mtp_acc >= kReproCodeToBlockAcc)
                move_to(DrafterKind::Block);
            return active;
        }

        if (probing && probe_left > 0) return probe_kind;

        // Productive plain DFlash-2 blocks (>= return_cut kept tokens/round) skip MTP probes cleanly.
        if (plain && is_block_drafter(active) && block_kept >= return_cut) return active;

        // At long context (>= 32K), once MTP holds the pooled lead and matches or beats block_tok_ms, skip periodic
        // DFlash-2 probes (and their deferred-tap flushes) unless MTP throughput falls behind or yield hits return_cut.
        if (plain && long_ctx && active == DrafterKind::Mtp && lead[1].moves_to(DrafterKind::Mtp) &&
            mtp_tok_ms >= block_tok_ms)
            return active;

        // Fast 4-round prose-to-MTP entry on unmistakably low-acceptance prose ONLY (saves 4 rounds vs kMinDwell=8
        // without prematurely yanking short-context Conversational blocks at 56-63% acceptance into MTP probes).
        if (is_block_drafter(active) && mtp_tok_ms == 0.0 && dwell >= kFastProseDwell && block_acc <= kFastProseAcc) {
            return start_probe(DrafterKind::Mtp);
        }

        if (dwell >= kMinDwell) {
            bool trigger = false;
            DrafterKind alt = DrafterKind::Mtp;
            if (is_block_drafter(active)) {
                alt = DrafterKind::Mtp;
                // Healthy short-context Conversational blocks (>= 3 kept & > 58% acc) stay on DFlash-2 without probes.
                const bool healthy_conv = plain && !long_ctx && block_kept >= kThinBlock && block_acc > kLowAccInitProbe;
                // On plain DFlash-2 packs, high acceptance (>= 0.72, e.g. code/100K) strongly favors parallel block
                // drafting over sequential MTP chains, so avoid eager round-8 MTP probes on high-acc code.
                const bool init_probe =
                    (mtp_tok_ms == 0.0) &&
                    (block_acc <= kLowAccInitProbe || (!caps_.has_dflash2 && block_acc >= kHighAccInitProbe));
                const bool shift_probe =
                    !plain && (mtp_tok_ms > 0.0) && (std::abs(block_acc - settled_acc) >= kAccShiftTrigger);
                if (shift_probe) probe_interval = kProbeEvery;
                trigger = !healthy_conv && (init_probe || shift_probe || since_probe >= probe_interval);
            } else {
                alt = DrafterKind::Block;
                const bool init_probe = !plain && (block_tok_ms == 0.0);
                const bool plain_upshift =
                    plain && !long_ctx && (mtp_acc - settled_acc >= kAccShiftTrigger) && mtp_kept >= kThinBlock;
                const bool shift_probe =
                    (!plain && (block_tok_ms > 0.0) && (std::abs(mtp_acc - settled_acc) >= kAccShiftTrigger)) ||
                    plain_upshift;
                if (shift_probe) probe_interval = kProbeEvery;
                trigger = init_probe || shift_probe || since_probe >= probe_interval;
            }
            if (trigger) return start_probe(alt);
        }
        return active;
    }
};

}  // namespace basalt::models::qwen4exp::serve

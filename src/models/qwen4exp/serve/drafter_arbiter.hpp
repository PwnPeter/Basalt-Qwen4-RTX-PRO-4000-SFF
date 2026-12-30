// src/models/qwen4exp/serve/drafter_arbiter.hpp - zero-tax 3-gate adaptive multi-regime drafter arbiter
// switching losslessly between block speculation (`dmtp` / `dflash2`) and native `MTP` per slot and concurrency.
//
// Host-only header (zero CUDA dependencies) so CPU unit tests exercise all 3 gates, EWMA hysteresis, probing,
// rollback, deterministic `--reproducible` fallback, think-tag tracking (including greedy temp=0), and vocab parsing.
#pragma once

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
/// - `Dflash2`: explicit plain `DFlash-2` (preferred on `C=2 && ctx>=32K && !think && !high_entropy` when loaded).
enum class DrafterKind : uint8_t { Block, Mtp, Dflash2 };

inline constexpr bool is_block_drafter(DrafterKind k) { return k != DrafterKind::Mtp; }

/// Loaded drafter capabilities configured once at serving startup.
struct DrafterCaps {
    bool has_dflash2 = false;
    bool has_dmtp = true;
    bool has_mtp = true;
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

/// Engine-level Gate 1 concurrency + 3-way long-context arbiter (calibrated on live 60W RTX PRO 4000 EXACT_512):
/// - `C >= 4`: forces native `MTP` unconditionally.
/// - `C == 2 && max_ctx_pos >= 32768` (`2x75K`):
///   - inside `<think>` OR high-entropy (`min_acc <= 0.50`) -> native `MTP` (`314.9` vs `dmtp` `271.2`);
///   - else if plain `DFlash-2` is available (`caps.has_dflash2`) -> `DrafterKind::Dflash2` (`333.3 tok/s`);
///   - else (`dmtp + mtp` pack) -> native `MTP` (`314.9` vs `dmtp` `271.2`).
/// - `C >= 3 && max_ctx_pos >= 32768`: native `MTP`.
/// - `C = 2..3 && max_ctx_pos < 32768` (short C2/C3): probes `Block` (`4` rounds) vs `MTP` (`4` rounds) starting
///   with `Block`, locks whichever delivers `>= +3%` higher aggregate `round_tokens / round_ms`, re-probes every `64`.
/// - `--reproducible`: deterministic policy matching the live-silicon rules above.
struct ConcurrencyArbiter {
    static constexpr double kAlpha = 0.18;
    static constexpr double kSwitchMargin = 1.03;       // +3% aggregate tok/ms hysteresis
    static constexpr int kProbeLen = 4;
    static constexpr int kProbeEvery = 64;
    static constexpr int64_t kLongCtxConcurrent = 32768;
    static constexpr double kLongCtxHighEntropyAcc = 0.50;

    enum class Phase : uint8_t { ProbeBlock, ProbeMtp, Locked, ProbeAlt };

    struct Bucket {
        Phase phase = Phase::ProbeBlock;
        DrafterKind locked = DrafterKind::Block;
        DrafterKind alt = DrafterKind::Mtp;
        double block_tok_ms = 0.0;
        double mtp_tok_ms = 0.0;
        int left = kProbeLen;
        int since_probe = 0;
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
                 int64_t max_ctx_pos = 0) {
        if (reproducible || active_slots < 2 || active_slots > 3 || max_ctx_pos >= kLongCtxConcurrent) return;
        if (total_kept <= 0 || round_ms <= 0.0 || round_ms > 2000.0) return;
        Bucket& b = buckets[active_slots - 2];
        const DrafterKind norm_used = is_block_drafter(used) ? DrafterKind::Block : DrafterKind::Mtp;
        const double rate = (double) total_kept / round_ms;
        double& slot_ewma = (norm_used == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
        slot_ewma = (slot_ewma == 0.0) ? rate : (1.0 - kAlpha) * slot_ewma + kAlpha * rate;

        if (b.phase == Phase::ProbeBlock) {
            if (norm_used == DrafterKind::Block && --b.left <= 0) {
                b.phase = Phase::ProbeMtp;
                b.left = kProbeLen;
            }
        } else if (b.phase == Phase::ProbeMtp) {
            if (norm_used == DrafterKind::Mtp && --b.left <= 0) {
                b.phase = Phase::Locked;
                b.since_probe = 0;
                if (b.mtp_tok_ms >= b.block_tok_ms * kSwitchMargin) b.locked = DrafterKind::Mtp;
                else if (b.block_tok_ms >= b.mtp_tok_ms * kSwitchMargin) b.locked = DrafterKind::Block;
                else b.locked = (b.block_tok_ms >= b.mtp_tok_ms) ? DrafterKind::Block : DrafterKind::Mtp;
            }
        } else if (b.phase == Phase::ProbeAlt) {
            if (norm_used == b.alt && --b.left <= 0) {
                b.phase = Phase::Locked;
                b.since_probe = 0;
                const double alt_rate = (b.alt == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
                const double cur_rate = (b.locked == DrafterKind::Mtp) ? b.mtp_tok_ms : b.block_tok_ms;
                if (alt_rate > cur_rate * kSwitchMargin) {
                    b.locked = b.alt;
                    ++b.switches;
                } else {
                    ++b.rollbacks;
                }
            }
        } else {   // Phase::Locked
            if (++b.since_probe >= kProbeEvery) {
                b.phase = Phase::ProbeAlt;
                b.alt = (b.locked == DrafterKind::Mtp) ? DrafterKind::Block : DrafterKind::Mtp;
                b.left = kProbeLen;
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

/// Per-slot 3-gate adaptive drafter state machine v2 (`< 20 ns`/round):
/// 1. Gate 1 (Concurrency + 3-Way Long-Ctx): `C >= 4 -> Mtp`; `C == 2 && ctx >= 32K -> Dflash2` when plain DFlash-2
///    is loaded and `!think && !high_entropy` (`333.3 tok/s`), else `Mtp` (`314.9` vs `dmtp` `271.2`); short `C = 2..3`
///    delegated to `ConcurrencyArbiter`.
/// 2. Gate 2 (Reasoning): inside `<think>`/`[THINK]` -> `Mtp`; on `</think>`/`[/THINK]` -> immediate `Block`.
/// 3. Gate 3 (Fast 4-Round Prose Entry + Zero-Overhead Struct Series Lock + Rolling EWMA):
///    - Clearly prose (`block_acc <= 0.45`) enters MTP probe/switch at round `4` (`kFastProseDwell = 4`).
///    - Repeating series (`T = 16/24/32`, `acc >= 0.85`) or sustained `struct` (`acc >= 0.86` for `6` rounds) engages
///      zero-overhead `struct_locked` on `Block` (0 periodic MTP probes, auto-unlocks on `<think>` or `acc < 0.72`).
///    - General code/mixed workloads keep bidirectional rolling EWMA (`+5%` hysteresis, `kMinDwell = 8`, `kProbeEvery = 32`).
struct SlotArbiter {
    static constexpr double kAlpha = 0.18;          // EWMA smoothing
    static constexpr double kSwitchMargin = 1.05;   // +5% net tok/ms hysteresis
    static constexpr int kMinDwell = 8;             // min rounds before general EWMA flip
    static constexpr int kFastProseDwell = 4;       // fast 4-round prose-to-MTP entry
    static constexpr double kFastProseAcc = 0.48;   // clear prose EWMA threshold at round 4 (true acc <= ~0.38)
    static constexpr int kProbeEvery = 32;          // re-probe alternate drafter every N rounds
    static constexpr int kProbeLen = 4;             // probe window length

    // Zero-overhead struct series lock (`T=16/24/32` or sustained >= 0.86 acceptance outside <think>)
    static constexpr int kStructSeriesMinRows = 16;
    static constexpr double kStructSeriesAcc = 0.85;
    static constexpr double kStructLockAcc = 0.86;
    static constexpr int kStructLockDwell = 6;
    static constexpr double kStructUnlockAcc = 0.72;

    // Live early-probe triggers (bidirectional: works whether Block wins code [RTX] or MTP wins code [GB10])
    static constexpr double kLowAccInitProbe = 0.58;
    static constexpr double kHighAccInitProbe = 0.72;
    static constexpr double kAccShiftTrigger = 0.15;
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
    int dwell = 0, since_probe = 0, probe_left = 0;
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
        dwell = 0;
        since_probe = 0;
        probe_left = 0;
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
        dwell = 0;
        since_probe = 0;
        struct_locked = false;
        struct_streak = 0;
        const DrafterKind want = think.in_think ? DrafterKind::Mtp : DrafterKind::Block;
        if (active != want) {
            active = want;
            settled_acc = (active == DrafterKind::Mtp) ? mtp_acc : block_acc;
            ++switches;
            return true;
        }
        return false;
    }

    double current_acc() const { return is_block_drafter(active) ? block_acc : mtp_acc; }

    void observe_round(DrafterKind used, int kept, int offered, double round_ms, bool reproducible,
                       int window_rows = 0) {
        const DrafterKind norm_used = is_block_drafter(used) ? DrafterKind::Block : DrafterKind::Mtp;
        if (norm_used == DrafterKind::Mtp) ++mtp_rounds;
        else ++block_rounds;

        const bool wide_series = (window_rows >= kStructSeriesMinRows) && (window_rows > 1);
        const double round_acc =
            offered > 0
                ? std::clamp((double) std::max(0, kept - 1) / (double) offered, 0.0, 1.0)
                : (wide_series ? std::clamp((double) std::max(0, kept - 1) / (double) (window_rows - 1), 0.0, 1.0)
                               : -1.0);
        if (round_acc >= 0.0) {
            double& cur_acc = (norm_used == DrafterKind::Mtp) ? mtp_acc : block_acc;
            cur_acc = (1.0 - kAlpha) * cur_acc + kAlpha * round_acc;
        }
        if (!reproducible && kept > 0 && round_ms > 0.0 && round_ms < 2000.0) {
            const double rate = (double) kept / round_ms;
            double& cur_rate = (norm_used == DrafterKind::Mtp) ? mtp_tok_ms : block_tok_ms;
            cur_rate = (cur_rate == 0.0) ? rate : (1.0 - kAlpha) * cur_rate + kAlpha * rate;
        }

        // Gate 2 overrides Gate 3 probing and struct series lock while inside a reasoning block.
        if (think.in_think) {
            probing = false;
            probe_left = 0;
            struct_locked = false;
            struct_streak = 0;
            return;
        }

        // Zero-overhead struct series lock (`T=16/24/32` or sustained >= 0.86 acceptance on Block).
        if (norm_used == DrafterKind::Block) {
            if (wide_series && round_acc >= kStructSeriesAcc) {
                active = DrafterKind::Block;
                struct_locked = true;
                struct_streak = kStructLockDwell;
                block_acc = std::max(block_acc, round_acc);
                probing = false;
                probe_left = 0;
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
            if (--probe_left <= 0) {
                probing = false;
                since_probe = 0;
                dwell = 0;
                const double probe_rate = (probe_kind == DrafterKind::Mtp) ? mtp_tok_ms : block_tok_ms;
                const double active_rate = (active == DrafterKind::Mtp) ? mtp_tok_ms : block_tok_ms;
                if (!reproducible && active_rate > 0.0 && probe_rate > active_rate * kSwitchMargin) {
                    active = probe_kind;
                    ++switches;
                } else {
                    ++rollbacks;
                }
                settled_acc = (active == DrafterKind::Mtp) ? mtp_acc : block_acc;
            }
        } else if (!probing) {
            ++dwell;
            ++since_probe;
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
        return choose_solo(reproducible);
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
        return choose_solo(reproducible);
    }

private:
    DrafterKind choose_solo(bool reproducible) {
        // Gate 2: Reasoning block
        if (think.in_think) return DrafterKind::Mtp;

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
            if (fast_prose || (dwell >= kMinDwell && is_block_drafter(active) && block_acc <= kReproProseToMtpAcc)) {
                active = DrafterKind::Mtp;
                dwell = 0;
                since_probe = 0;
                settled_acc = mtp_acc;
                ++switches;
            } else if (dwell >= kMinDwell && active == DrafterKind::Mtp && mtp_acc >= kReproCodeToBlockAcc) {
                active = DrafterKind::Block;
                dwell = 0;
                since_probe = 0;
                settled_acc = block_acc;
                ++switches;
            }
            return active;
        }

        if (probing && probe_left > 0) return probe_kind;

        // Fast 4-round prose-to-MTP entry on unmistakably low-acceptance prose (saves 4 rounds vs kMinDwell=8).
        if (is_block_drafter(active) && mtp_tok_ms == 0.0 && dwell >= kFastProseDwell && block_acc <= kFastProseAcc) {
            probing = true;
            probe_kind = DrafterKind::Mtp;
            probe_left = kProbeLen;
            ++probes;
            return probe_kind;
        }

        if (dwell >= kMinDwell) {
            bool trigger = false;
            DrafterKind alt = DrafterKind::Mtp;
            if (is_block_drafter(active)) {
                alt = DrafterKind::Mtp;
                const bool init_probe = (mtp_tok_ms == 0.0) &&
                                        (block_acc <= kLowAccInitProbe || block_acc >= kHighAccInitProbe);
                const bool shift_probe = (mtp_tok_ms > 0.0) && (std::abs(block_acc - settled_acc) >= kAccShiftTrigger);
                trigger = init_probe || shift_probe || since_probe >= kProbeEvery;
            } else {
                alt = DrafterKind::Block;
                const bool init_probe = (block_tok_ms == 0.0);
                const bool shift_probe = (block_tok_ms > 0.0) && (std::abs(mtp_acc - settled_acc) >= kAccShiftTrigger);
                trigger = init_probe || shift_probe || since_probe >= kProbeEvery;
            }
            if (trigger) {
                probing = true;
                probe_kind = alt;
                probe_left = kProbeLen;
                ++probes;
                return probe_kind;
            }
        }
        return active;
    }
};

}  // namespace basalt::models::qwen4exp::serve

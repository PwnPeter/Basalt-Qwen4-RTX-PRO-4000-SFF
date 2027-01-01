// tests/spec/rename_suffix_corpus.hpp - standardized cross-stack regression corpus for Rename-Aware CopySuffix.
//
// Designed with a tiny adapter template so the same 7 test suites (rename edits, ordinary code negative control,
// prose negative control, overlapping prefixes & prompt-boundary whole-identifier rules, Unicode identifier BPE
// sequences, rejection rollback & lookahead parity, and session reset / cross-request isolation) can be reused
// unchanged across Basalt, Nano GB10, Strix Halo, Flash 422B, DeepSeek V4.1, and Splash.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::spec::test_corpus {

/// Deterministic whitespace/punctuation BPE-like tokenizer for corpus fixtures (supports ASCII + multi-byte UTF-8).
class MiniVocab {
public:
    int32_t id(std::string_view piece) {
        const std::string key(piece);
        auto it = to_id_.find(key);
        if (it != to_id_.end()) return it->second;
        const int32_t next = (int32_t) pieces_.size() + 10;   // reserve 0..9 for sentinels
        pieces_.push_back(key);
        to_id_.emplace(key, next);
        return next;
    }

    std::vector<int32_t> encode(std::initializer_list<const char*> toks) {
        std::vector<int32_t> out;
        out.reserve(toks.size());
        for (const char* t : toks) out.push_back(id(t));
        return out;
    }

private:
    std::vector<std::string> pieces_;
    std::map<std::string, int32_t> to_id_;
};

/// Runs the full 7-category Rename-Aware CopySuffix regression corpus against any drafter `DrafterT` exposing:
///   DrafterT(int min_match, int max_match), sync(const int32_t*, size_t), reset(),
///   append(const int32_t*, size_t), append(int32_t), propose(int, int32_t*),
///   propose_after(const int32_t*, size_t, int, int32_t*, int*) const, last_match() const, size() const.
template <class DrafterT, class CheckFn>
inline void run_rename_suffix_corpus(CheckFn check) {
    const auto stream_reply = [](DrafterT& d, const std::vector<int32_t>& reply) {
        int32_t probe = 0;
        for (int32_t t : reply) {
            d.append(t);
            (void) d.propose(1, &probe);   // mimics live decode loop: propose after each accepted token
        }
    };
    const auto proposes_exact = [](DrafterT& d, const std::vector<int32_t>& want) {
        std::vector<int32_t> got(want.size(), -1);
        const int k = d.propose((int) want.size(), got.data());
        return k == (int) want.size() && std::equal(want.begin(), want.end(), got.begin());
    };

    // -------------------------------------------------------------------------
    // 1. Rename edits: single-token, multi-token shrinking, multi-token expanding,
    //    concurrent multi-renames (8 slots + 9th eviction), and propose() idempotency.
    // -------------------------------------------------------------------------
    {
        MiniVocab v;
        const auto prompt = v.encode({
            "def", " ", "run", "(", "old", "_", "ctx", ")", ":", "\n",
            "  ", "x", "=", "old", "_", "ctx", ".", "load", "(", ")", "\n",
            "  ", "y", "=", "old", "_", "ctx", ".", "step", "(", "x", ")", "\n",
            "  ", "return", " ", "old", "_", "ctx", ".", "done", "(", "y", ")", "\n"
        });
        // Multi-token shrink: ["old", "_", "ctx"] (3 tokens) -> ["session"] (1 token)
        const auto reply_prefix = v.encode({
            "---", "def", " ", "run", "(", "session", ")", ":", "\n",
            "  ", "x", "=", "session", ".", "load", "(", ")", "\n",
            "  ", "y", "="
        });
        const auto want_next = v.encode({
            "session", ".", "step", "(", "x", ")", "\n",
            "  ", "return", " ", "session", ".", "done", "(", "y", ")", "\n"
        });
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply_prefix);
        // Repeated propose() without append() must remain strictly idempotent.
        check(proposes_exact(d, want_next) && proposes_exact(d, want_next),
              "corpus[1a]: multi-token shrinking rename proposes consistently and idempotently");
    }
    {
        // Multi-token expanding rename: ["cfg"] (1 token) -> ["runtime", "_", "config", "_", "v2"] (5 tokens)
        MiniVocab v;
        const auto prompt = v.encode({
            "fn", " ", "init", "(", "cfg", ")", "{",
            "a", "=", "cfg", ".", "k", ";",
            "b", "=", "cfg", ".", "m", ";",
            "c", "=", "cfg", ".", "z", ";", "}"
        });
        const auto reply = v.encode({
            "///", "fn", " ", "init", "(", "runtime", "_", "config", "_", "v2", ")", "{",
            "a", "="
        });
        const auto want = v.encode({
            "runtime", "_", "config", "_", "v2", ".", "k", ";",
            "b", "=", "runtime", "_", "config", "_", "v2", ".", "m", ";"
        });
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply);
        check(proposes_exact(d, want),
              "corpus[1b]: single-to-multi expanding rename crosses multiple occurrences");
    }
    {
        // 9 distinct renames overflow kRenames=8 ring buffer cleanly without corrupting active renames.
        std::vector<int32_t> prompt;
        std::vector<int32_t> reply{1};
        for (int i = 0; i < 9; ++i) {
            const int32_t base = 1000 + i * 20;
            const int32_t old_tok = 200 + i;
            const int32_t new_tok = 300 + i;
            const int32_t seg[] = {base, base + 1, base + 2, base + 3, old_tok, base + 4, base + 5, base + 6};
            prompt.insert(prompt.end(), std::begin(seg), std::end(seg));
            const int32_t rep[] = {base, base + 1, base + 2, base + 3, new_tok, base + 4, base + 5, base + 6};
            reply.insert(reply.end(), std::begin(rep), std::end(rep));
        }
        // Repeat slot 0 (evicted by slot 8) and slot 8 (most recent, retained) in prompt tail.
        const int32_t tail_prompt[] = {5000, 5001, 5002, 200, 5003, 5004, 5005, 208, 5006, 5007, 5008};
        prompt.insert(prompt.end(), std::begin(tail_prompt), std::end(tail_prompt));
        const int32_t tail_reply[] = {5000, 5001, 5002};
        reply.insert(reply.end(), std::begin(tail_reply), std::end(tail_reply));

        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply);
        // Slot 0 (200->300) was evicted by slot 8 (208->308), so 200 stays literal while 208 renames to 308.
        check(proposes_exact(d, {200, 5003, 5004, 5005, 308, 5006, 5007, 5008}),
              "corpus[1c]: 9th rename evicts oldest slot (FIFO) while preserving newest rename");
    }

    // -------------------------------------------------------------------------
    // 2. Ordinary code negative control: insertions and bugfixes without renames
    //    must NOT learn spurious renames or corrupt subsequent verbatim code.
    // -------------------------------------------------------------------------
    {
        MiniVocab v;
        const auto prompt = v.encode({
            "int", " ", "sum", "(", "int", " ", "a", ",", "int", " ", "b", ")", "{",
            "int", " ", "acc", "=", "a", "+", "b", ";",
            "return", " ", "acc", ";", "}", "\n",
            "int", " ", "mul", "(", "int", " ", "x", ",", "int", " ", "y", ")", "{",
            "int", " ", "prod", "=", "x", "*", "y", ";",
            "return", " ", "prod", ";", "}"
        });
        // Reply inserts a guard line ("if(a<0)return 0;") rather than renaming any token.
        const auto reply = v.encode({
            "//ok", "int", " ", "sum", "(", "int", " ", "a", ",", "int", " ", "b", ")", "{",
            "if", "(", "a", "<", "0", ")", "return", " ", "0", ";",
            "int", " ", "acc", "=", "a", "+", "b", ";",
            "return", " ", "acc", ";", "}", "\n",
            "int", " ", "mul", "("
        });
        const auto want = v.encode({
            "int", " ", "x", ",", "int", " ", "y", ")", "{",
            "int", " ", "prod", "=", "x", "*", "y", ";",
            "return", " ", "prod", ";", "}"
        });
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply);
        check(proposes_exact(d, want),
              "corpus[2]: ordinary code insertion negative control learns zero spurious renames");
    }

    // -------------------------------------------------------------------------
    // 3. Prose negative control: natural-language text with occasional shared
    //    trigrams and varied continuation must NOT trigger false substitutions.
    // -------------------------------------------------------------------------
    {
        MiniVocab v;
        const auto prompt = v.encode({
            "The", " ", "quick", " ", "brown", " ", "fox", " ", "jumps", " ", "over", " ", "the", " ", "lazy", " ", "dog", ".",
            " ", "Later", " ", "in", " ", "the", " ", "story", " ", "the", " ", "fox", " ", "sleeps", " ", "quietly", "."
        });
        // Fresh prose with no long verbatim copy except a single shared 3-token phrase "in the story" -> diverges naturally.
        const auto reply = v.encode({
            "Answer", ":", " ", "A", " ", "brief", " ", "summary", " ", "explains", " ", "why", " ",
            "animals", " ", "rest", " ", "in", " ", "the", " ", "story", " ", "after", " ", "running", " ", "far", "."
        });
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply);
        int32_t out[8] = {};
        check(d.propose(8, out) == 0,
              "corpus[3]: prose negative control emits zero bogus rename proposals after natural divergence");
    }

    // -------------------------------------------------------------------------
    // 4. Overlapping prefixes & prompt-end whole-identifier boundary rules.
    // -------------------------------------------------------------------------
    {
        // Both [70, 71] -> [91, 92] AND [70] -> [90] coexist in kept[]; [70, 71] MUST pick longest-prefix [91, 92],
        // while standalone [70] followed by non-71 picks [90].
        const std::vector<int32_t> prompt{
            10, 11, 12, 70, 71, 13, 14, 15,      // occurrence 1 of longer prefix [70, 71]
            70, 16, 17, 18,                      // occurrence 1 of shorter name [70]
            70, 71, 19, 20, 21,                  // occurrence 2 of [70, 71] -> must propose [91, 92]
            70, 22, 23, 24,                      // occurrence 2 of [70]     -> must propose [90]
            70, 71, 25, 26                       // occurrence 3 of [70, 71]
        };
        const std::vector<int32_t> reply{
            1, 10, 11, 12, 91, 92, 13, 14, 15,   // learns [70, 71] -> [91, 92]
            90, 16, 17, 18                       // learns [70] -> [90] alongside [70, 71]
        };
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply);
        check(proposes_exact(d, {91, 92, 19, 20, 21, 90, 22, 23, 24, 91, 92, 25, 26}),
              "corpus[4a]: overlapping prefixes choose longest match ([70,71]->[91,92]) while preserving shorter ([70]->[90])");

        // Whole-identifier-in-prompt boundary: prompt ends halfway through [70, 71] (only [70] in prompt, [71] in reply).
        const std::vector<int32_t> cut_prompt{10, 11, 12, 70, 71, 13, 14, 15, 70};
        const std::vector<int32_t> cut_reply{71, 10, 11, 12, 91, 13, 14, 15};
        DrafterT cut(3, 64);
        cut.sync(cut_prompt.data(), cut_prompt.size());
        stream_reply(cut, cut_reply);
        int32_t next_tok = -1;
        check(cut.propose(1, &next_tok) == 1 && next_tok == 70,
              "corpus[4b]: partial old name split across prompt/reply boundary is never renamed");
    }

    // -------------------------------------------------------------------------
    // 5. Unicode identifiers (UTF-8 multi-byte BPE pieces: accented Latin, Greek, CJK).
    // -------------------------------------------------------------------------
    {
        MiniVocab v;
        const auto prompt = v.encode({
            "const", " ", "var", " ", "caf\xC3\xA9", "_", "donn\xC3\xA9\x65s", "=", "1", ";",
            "log", "(", "caf\xC3\xA9", "_", "donn\xC3\xA9\x65s", ")", ";",
            "const", " ", "let", " ", "\xCE\xB1", "_", "\xE3\x83\x87\xE3\x83\xBC\xE3\x82\xBF", "=", "2", ";",
            "use", "(", "\xCE\xB1", "_", "\xE3\x83\x87\xE3\x83\xBC\xE3\x82\xBF", ",", "caf\xC3\xA9", "_", "donn\xC3\xA9\x65s", ")", ";"
        });
        const auto reply = v.encode({
            "---", "const", " ", "var", " ", "th\xC3\xA9", "_", "r\xC3\xA9sultats", "=", "1", ";",
            "log", "(", "th\xC3\xA9", "_", "r\xC3\xA9sultats", ")", ";",
            "const", " ", "let", " ", "\xCE\xB4", "_", "\xE6\x83\x85\xE5\xA0\xB1", "=", "2", ";",
            "use", "("
        });
        const auto want = v.encode({
            "\xCE\xB4", "_", "\xE6\x83\x85\xE5\xA0\xB1", ",", "th\xC3\xA9", "_", "r\xC3\xA9sultats", ")", ";"
        });
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, reply);
        check(proposes_exact(d, want),
              "corpus[5]: multi-token Unicode UTF-8 identifiers (Latin accents, Greek, CJK) rename cleanly");
    }

    // -------------------------------------------------------------------------
    // 6. Rejection rollback & lookahead parity (`propose_after` vs `append` + `propose`).
    // -------------------------------------------------------------------------
    {
        const std::vector<int32_t> prompt{
            200, 201, 202, 203, 7, 8, 204, 205, 206, 207, 7, 8, 208, 209, 210, 211, 7, 8, 212, 213, 214
        };
        // Learn [7, 8] -> [90, 91] (2-token new name) so we can test mid-rename rejection too!
        const std::vector<int32_t> setup{1, 200, 201, 202, 203, 90, 91, 204, 205, 206, 207};
        DrafterT d(3, 64);
        d.sync(prompt.data(), prompt.size());
        stream_reply(d, setup);

        // (a) Before rollback: d proposes [90, 91, 208, 209, 210, 211, 90, 91].
        const std::vector<int32_t> baseline_want{90, 91, 208, 209, 210, 211, 90, 91};
        check(proposes_exact(d, baseline_want), "corpus[6a]: baseline rename proposal active before lookahead");

        // (b) Speculative lookahead with rejection at written==0 (reply keeps old token 7) MUST NOT mutate d!
        int32_t ahead_rej0[6] = {}, live_rej0[6] = {};
        int match_rej0 = 0;
        const int32_t reject_at_0[] = {7, 8, 208};
        const int k_rej0 = d.propose_after(reject_at_0, 3, 6, ahead_rej0, &match_rej0);
        // Live drafter `d` MUST still propose the original rename untouched (rollback invariance!).
        check(proposes_exact(d, baseline_want),
              "corpus[6b]: propose_after rejection rollback leaves live drafter state completely unmutated");

        // (c) Mid-rename rejection (written==1: accepted 90, rejected 91 with 999) MUST NOT mutate d, and must match append!
        int32_t ahead_mid[6] = {}, live_mid[6] = {};
        int match_mid = 0;
        const int32_t reject_mid[] = {90, 999, 208, 209, 210};
        const int k_mid = d.propose_after(reject_mid, 5, 6, ahead_mid, &match_mid);
        check(proposes_exact(d, baseline_want),
              "corpus[6c]: mid-rename propose_after rejection leaves live drafter state completely unmutated");

        // Verify parity against real append() on clones for both rejection scenarios.
        DrafterT clone_rej0 = d;
        clone_rej0.append(reject_at_0, 3);
        const int k_live0 = clone_rej0.propose(6, live_rej0);
        check(k_rej0 == k_live0 && k_rej0 == 6 && std::equal(ahead_rej0, ahead_rej0 + k_rej0, live_rej0) &&
                  clone_rej0.last_match() == match_rej0 && live_rej0[3] == 7 && live_rej0[4] == 8,
              "corpus[6d]: written==0 rejection forgets rename and matches propose_after bit-for-bit");

        DrafterT clone_mid = d;
        clone_mid.append(reject_mid, 5);
        const int k_live_mid = clone_mid.propose(6, live_mid);
        check(k_mid == k_live_mid && std::equal(ahead_mid, ahead_mid + k_mid, live_mid) &&
                  clone_mid.last_match() == match_mid,
              "corpus[6e]: mid-rename rejection matches propose_after bit-for-bit");
    }

    // -------------------------------------------------------------------------
    // 7. Session reset & cross-request isolation (reset, sync, sync_and_append, self-copy).
    // -------------------------------------------------------------------------
    {
        const std::vector<int32_t> prompt_a{
            300, 301, 302, 303, 7, 8, 304, 305, 306, 307, 7, 8, 308, 309, 310
        };
        const std::vector<int32_t> reply_a{1, 300, 301, 302, 303, 99, 304, 305, 306};
        DrafterT d(3, 64);
        d.sync(prompt_a.data(), prompt_a.size());
        stream_reply(d, reply_a);
        check(proposes_exact(d, {307, 99, 308, 309, 310}), "corpus[7a]: request A learns rename 7,8 -> 99");

        // Request B via sync() with identical prompt must NOT inherit request A's rename.
        d.sync(prompt_a.data(), prompt_a.size());
        stream_reply(d, {1, 304, 305, 306});
        check(proposes_exact(d, {307, 7, 8, 308, 309, 310}),
              "corpus[7b]: sync() resets rename table cleanly with zero cross-request leakage");

        // Request C via reset() + sync() + sync_and_append() with prepared index.
        d.sync(prompt_a.data(), prompt_a.size());
        stream_reply(d, reply_a);
        check(proposes_exact(d, {307, 99, 308}), "corpus[7c]: rename re-established before reset()");
        DrafterT prepared(3, 64);
        prepared.sync(prompt_a.data(), prompt_a.size());
        d.sync_and_append(prompt_a.data(), prompt_a.size(), 1, &prepared);
        stream_reply(d, {304, 305, 306});
        check(proposes_exact(d, {307, 7, 8, 308, 309, 310}),
              "corpus[7d]: sync_and_append() with prepared index clears prior request renames");

        // Multi-turn prefix extension: sync() with a superset prompt (`extend == true`) must also wipe prior renames
        // and advance `renames_.prompt` to the extended prompt length.
        d.sync(prompt_a.data(), prompt_a.size());
        stream_reply(d, reply_a);
        check(proposes_exact(d, {307, 99, 308}), "corpus[7g]: rename active before multi-turn prefix extension");
        std::vector<int32_t> extended = prompt_a;
        extended.insert(extended.end(), reply_a.begin(), reply_a.end());
        extended.insert(extended.end(), {400, 401, 402, 7, 8, 403, 404, 405});
        d.sync(extended.data(), extended.size());
        stream_reply(d, {2, 400, 401, 402});
        check(proposes_exact(d, {7, 8, 403, 404, 405}),
              "corpus[7h]: multi-turn sync() prefix extension clears prior renames cleanly");

        // Explicit reset() forgets all history and renames.
        d.reset();
        check(d.size() == 0 && d.last_match() == 0, "corpus[7e]: reset() clears size and last_match");
        d.sync(prompt_a.data(), prompt_a.size());
        stream_reply(d, {1, 304, 305, 306});
        check(proposes_exact(d, {307, 7, 8, 308}), "corpus[7f]: post-reset() session has clean rename state");
    }
}

}  // namespace basalt::spec::test_corpus

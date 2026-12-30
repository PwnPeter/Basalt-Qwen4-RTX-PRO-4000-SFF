// include/basalt/models/qwen4exp/decode/deferred_mtp_ring.hpp - circular host metadata for zero-tax standby
// MTP residual rows buffered while `--drafter auto` runs DFlash-2 / DMTP, eliminating periodic synchronous
// `mtp.flush()` + `prefill_cur()` stalls during sustained block-drafter decode.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::core {

/// Fixed-capacity (64-row) circular ring metadata reusing `MtpDrafter::pend_R_[id]` (`kPendRows = 64`) in-place
/// with zero extra VRAM. While a slot stays in DFlash-2 mode, incoming kept rows overwrite the oldest ring entries
/// via tiny async D2D copies without ever triggering synchronous MTP prefill; only when the arbiter actually switches
/// Block -> MTP does `flush()` project the retained contiguous tail in 1 or 2 chronological spans.
/// Host-only (zero CUDA dependencies) so CPU unit tests verify wrap, overflow, rewind, and flush order directly.
struct DeferredMtpRingMeta {
    static constexpr int kCap = 64;

    struct CopySpan {
        int dst_row = 0;   ///< starting row inside `pend_R_[id]` in [0, kCap)
        int src_off = 0;   ///< row offset within the incoming [0, n) batch
        int len = 0;       ///< number of contiguous rows to copy
    };
    struct FlushSpan {
        int ring_row = 0;  ///< starting row inside `pend_R_[id]` in [0, kCap)
        int len = 0;       ///< number of contiguous rows in this slice
        int64_t pos0 = 0;  ///< sequence cell of the first row in this slice
        int tok_off = 0;   ///< offset inside `out_toks[0..total)` for this slice's next tokens
    };

    int64_t pos[kCap] = {};
    int32_t tok[kCap] = {};
    int head = 0;
    int count = 0;
    bool overflowed = false;

    void clear() {
        head = 0;
        count = 0;
        overflowed = false;
    }

    bool empty() const { return count == 0; }
    int size() const { return count; }

    int64_t oldest_pos() const { return count > 0 ? pos[head] : 0; }

    int64_t next_expected_pos() const {
        if (count <= 0) return -1;
        return pos[(head + count - 1) % kCap] + 1;
    }

    bool operator==(const DeferredMtpRingMeta& o) const {
        if (head != o.head || count != o.count || overflowed != o.overflowed) return false;
        for (int i = 0; i < count; ++i) {
            const int idx = (head + i) % kCap;
            if (pos[idx] != o.pos[idx] || tok[idx] != o.tok[idx]) return false;
        }
        return true;
    }

    /// Adopts existing contiguous linear rows `[0, n)` already residing in `pend_R_[id]` without copying device memory.
    void adopt_linear(int64_t pos0, const int32_t* next_tokens, int n) {
        clear();
        if (n <= 0 || next_tokens == nullptr) return;
        const int keep = std::min(n, kCap);
        const int skip = n - keep;
        head = skip;
        count = keep;
        overflowed = skip > 0;
        for (int i = 0; i < keep; ++i) {
            const int idx = (head + i) % kCap;
            pos[idx] = pos0 + skip + i;
            tok[idx] = next_tokens[skip + i];
        }
    }

    /// Records `n` contiguous residual rows starting at cell `pos0` with their paired `next_tokens[0..n)`.
    /// Returns 0, 1, or 2 contiguous device-copy spans in `out`. Automatically clears on non-contiguous rewind.
    int push(int64_t pos0, const int32_t* next_tokens, int n, CopySpan out[2]) {
        if (n <= 0 || next_tokens == nullptr) return 0;
        if (count > 0 && next_expected_pos() != pos0) clear();
        if (n >= kCap) {
            const int src_skip = n - kCap;
            clear();
            overflowed = true;
            head = 0;
            count = kCap;
            for (int i = 0; i < kCap; ++i) {
                pos[i] = pos0 + src_skip + i;
                tok[i] = next_tokens[src_skip + i];
            }
            out[0] = CopySpan{0, src_skip, kCap};
            return 1;
        }
        if (count + n > kCap) {
            const int drop = count + n - kCap;
            head = (head + drop) % kCap;
            count -= drop;
            overflowed = true;
        }
        const int tail = (head + count) % kCap;
        const int first = std::min(n, kCap - tail);
        for (int i = 0; i < n; ++i) {
            const int idx = (tail + i) % kCap;
            pos[idx] = pos0 + i;
            tok[idx] = next_tokens[i];
        }
        count += n;
        out[0] = CopySpan{tail, 0, first};
        if (n > first) {
            out[1] = CopySpan{0, first, n - first};
            return 2;
        }
        return 1;
    }

    /// Extracts 0, 1, or 2 chronological flush spans, packs their paired tokens into `out_toks[0..total)`,
    /// and clears the ring.
    int take_flush(FlushSpan out[2], int32_t out_toks[kCap], bool& had_overflow, int64_t& first_pos) {
        had_overflow = overflowed;
        if (count <= 0) {
            first_pos = 0;
            overflowed = false;
            return 0;
        }
        first_pos = pos[head];
        const int first = std::min(count, kCap - head);
        for (int i = 0; i < first; ++i) out_toks[i] = tok[head + i];
        out[0] = FlushSpan{head, first, pos[head], 0};
        int spans = 1;
        if (count > first) {
            const int second = count - first;
            for (int i = 0; i < second; ++i) out_toks[first + i] = tok[i];
            out[1] = FlushSpan{0, second, pos[0], first};
            spans = 2;
        }
        clear();
        return spans;
    }
};

}  // namespace basalt::core

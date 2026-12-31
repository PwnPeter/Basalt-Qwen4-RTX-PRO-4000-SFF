// include/basalt/models/qwen4exp/decode/deferred_tap_ring.hpp - circular host metadata for zero-tax deferred
// target taps buffered while the adaptive drafter arbiter runs native MTP instead of DFlash-2 / DMTP.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::core {

/// Fixed-capacity (256-row) circular ring metadata tracking deferred target tap rows buffered in VRAM (`5 MiB/slot`
/// at `5` tapped layers × `N=2048` × `2 B`) while a slot runs in native MTP mode. Zero CUDA dependencies so host unit
/// tests verify wrap-around, overflow gap tracking, contiguous flush slicing, and conversation reset directly.
struct DeferredTapRingMeta {
    static constexpr int kCap = 256;

    struct CopySpan {
        int dst_row = 0;   ///< starting row inside the circular VRAM buffer [0, kCap)
        int src_off = 0;   ///< row offset within the incoming [0, n) batch
        int len = 0;       ///< number of contiguous rows to copy
    };
    struct FlushSpan {
        int ring_row = 0;  ///< starting row inside the circular VRAM buffer [0, kCap)
        int len = 0;       ///< number of contiguous rows in this slice
        int64_t pos0 = 0;  ///< sequence position of the first row in this slice
    };

    int64_t pos[kCap] = {};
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

    /// Whether `n` rows at `pos0` continue the buffered ones but no longer fit: a caller that needs them all flushes first.
    bool spills(int64_t pos0, int n) const { return count > 0 && next_expected_pos() == pos0 && count + n > kCap; }

    /// Records `n` contiguous tap rows starting at sequence position `pos0` and fills `out[0..ret)` with the 1 or 2
    /// contiguous destination spans inside the circular `[0, kCap)` buffer. Resets automatically if `pos0` is not
    /// contiguous with the buffered tail (e.g. after a conversation rewind or slot reuse).
    int push(int64_t pos0, int n, CopySpan out[2]) {
        if (n <= 0) return 0;
        if (count > 0 && next_expected_pos() != pos0) clear();
        if (n >= kCap) {
            const int src_skip = n - kCap;
            clear();
            overflowed = true;
            head = 0;
            count = kCap;
            for (int i = 0; i < kCap; ++i) pos[i] = pos0 + src_skip + i;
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
        for (int i = 0; i < n; ++i) pos[(tail + i) % kCap] = pos0 + i;
        count += n;
        out[0] = CopySpan{tail, 0, first};
        if (n > first) {
            out[1] = CopySpan{0, first, n - first};
            return 2;
        }
        return 1;
    }

    /// Extracts 0, 1, or 2 contiguous flush slices in chronological order and resets the ring. Sets `had_overflow`
    /// if older rows were evicted past `kCap` (the caller must then advance `from_[sess]` to `first_pos` via
    /// `forget_before` / `skip_prompt_gap` before projecting the buffered tail).
    int take_flush(FlushSpan out[2], bool& had_overflow, int64_t& first_pos) {
        had_overflow = overflowed;
        if (count <= 0) {
            first_pos = 0;
            overflowed = false;
            return 0;
        }
        first_pos = pos[head];
        const int first = std::min(count, kCap - head);
        out[0] = FlushSpan{head, first, pos[head]};
        int spans = 1;
        if (count > first) {
            out[1] = FlushSpan{0, count - first, pos[0]};
            spans = 2;
        }
        clear();
        return spans;
    }
};

}  // namespace basalt::core

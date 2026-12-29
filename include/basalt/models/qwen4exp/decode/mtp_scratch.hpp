#pragma once

#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::core::mtp_detail {

constexpr int kHiddenChunk = 8;

// The slot pass writes one compact record, in the same order on the host and the device.
struct PassRecord {
    int rows, heads;
    int steps() const { return rows; }
    int positions() const { return steps() + 4 * rows; }
    int words() const { return positions() + heads * rows; }
};

// Each input may be a slice of the verifier window. A partially overlapping copy needs scratch.
inline bool overlap(uintptr_t a, uintptr_t b, size_t bytes) {
    return (a < b ? b - a : a - b) < bytes;
}

// Keep the projection order. Read the original (possibly scattered) residuals in independent RMS rows.
template<class Slot, class Visit>
void hidden_chunks(const Slot* slots, int count, size_t stride, Visit visit) {
    int first = 0;
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < slots[i].T; j += kHiddenChunk)
            visit(slots[i].R_rows + (size_t) j * stride, first + j, std::min(kHiddenChunk, slots[i].T - j));
        first += slots[i].T;
    }
}

// The attention projection takes one wide row per token. The hidden projection takes one row per
// hyper-connection stream, in chunks that can outgrow a short window's attention scratch.
inline std::size_t draft_q8_bytes(int width, int attention, int streams, int tokens) {
    using basalt::kernels::native_q8_1_bytes;
    return std::max(native_q8_1_bytes(std::max(width, attention), tokens),
                    native_q8_1_bytes(width, std::min(kHiddenChunk, tokens * streams)));
}

}  // namespace basalt::core::mtp_detail

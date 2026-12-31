#pragma once

#include <cstddef>

namespace basalt::models::qwen4exp::serve {

/// The order of a round's copies through a pinned ring of two halves: one half's reads run while the other's uploads drain.
struct PromotionRing {
    static constexpr int kHalf = 4;
    static constexpr int kSlots = 2 * kHalf;

    /// Queues `n` copies in order. `file(i)` is the descriptor copy i is read from, negative when its bytes are in RAM.
    /// `read(fd, first, copies, count)` fills the slots from `first` on, at most a half and from one descriptor.
    /// `upload(i, slot)` queues a copy (slot -1: from RAM). `fence(half)` marks the end of a half's uploads, or drains the
    /// stream and returns false; `drain(half)` waits for that mark before the half is read into again.
    template <class File, class Read, class Upload, class Fence, class Drain>
    static void run(size_t n, File file, Read read, Upload upload, Fence fence, Drain drain) {
        bool live[2] = {};
        for (size_t at = 0, half = 0; at < n;) {
            size_t copies[kHalf], end = at;
            int count = 0, fd = -1;
            for (; end < n; ++end) {
                const int f = file(end);
                if (f < 0) continue;
                if (count == kHalf || (count > 0 && f != fd)) break;
                fd = f;
                copies[count++] = end;
            }
            const int first = (int) half * kHalf;
            if (count > 0) {
                if (live[half]) drain((int) half);
                read(fd, first, copies, count);
            }
            for (int k = 0; at < end; ++at) upload(at, k < count && copies[k] == at ? first + k++ : -1);
            if (count > 0) {
                live[half] = fence((int) half);
                half ^= 1;
            }
        }
    }
};

}  // namespace basalt::models::qwen4exp::serve

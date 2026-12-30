#pragma once

#include "basalt/core/staged_read.hpp"

namespace basalt::models::qwen4exp::serve {

// A swap may borrow one unused pinned place until the upload fence. It never becomes a RAM home.
struct SwapStage {
    uint8_t* dst = nullptr;
    uint64_t place = 0, pos = 0;
    size_t bytes = 0;
    int fd = -1;
    bool ready = false;

    template <class Source>
    bool reserve(Source& src, int layer, int expert, size_t n) {
        const uint64_t pinned = src.pinned_bytes();
        // A spare has no padding for a rounded read at either end.
        if (n == 0 || n > pinned || n % core::kStageAlign || !src.file_extent(layer, expert, fd, pos) ||
            pos % core::kStageAlign) return false;
        dst = src.spare_take(layer, place, expert);
        if (!dst) return false;
        if (place > pinned - n || (uintptr_t) dst % core::kStageAlign) {
            release(src, layer);
            return false;
        }
        bytes = n;
        return true;
    }

    template <class Source>
    void release(Source& src, int layer) {
        if (dst) src.spare_return(layer, place);
        *this = {};
    }
};

}  // namespace basalt::models::qwen4exp::serve

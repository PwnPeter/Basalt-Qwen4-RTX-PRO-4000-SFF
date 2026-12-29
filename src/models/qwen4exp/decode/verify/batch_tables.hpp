#pragma once

#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::core::verify_detail {

// A captured graph visits exactly 'width' rows and at most that many segments. The two tables
// have fixed origins, even when the previous replay had a different number of rows or slots.
inline void pad_qsa_tables(kernels::QsaSeg* table, int rows, int slots, int width) {
    constexpr kernels::QsaSeg masked{-1, 0, 0, 0};
    std::fill(table + rows, table + width, masked);
    auto* segments = table + kernels::kQsaSegMaxRows;
    std::fill(segments + slots, segments + width, masked);
}

inline void stage_qsa_tables(kernels::MappedSegs& copies, kernels::QsaSeg* rows, kernels::QsaSeg* segments,
                             const kernels::QsaSeg* mapped, int width) {
    constexpr int words = sizeof(kernels::QsaSeg) / sizeof(int32_t);
    copies.add((int32_t*) rows, (const int32_t*) mapped, width * words);
    copies.add((int32_t*) segments, (const int32_t*) (mapped + kernels::kQsaSegMaxRows), width * words);
}

}  // namespace basalt::core::verify_detail

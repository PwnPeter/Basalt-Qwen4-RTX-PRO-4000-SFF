#pragma once

#include "basalt/kernels/bf16_bits.hpp"
#include <cstddef>
#include <cstring>

namespace basalt::kernels::ple_detail {

#ifdef __CUDACC__
#define PLE_INLINE __host__ __device__ __forceinline__
#else
#define PLE_INLINE inline
#endif

// The prompt residual uses the same bit rounding as the in-place narrowing pass.
PLE_INLINE uint16_t narrow(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof bits);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// One channel, oldest sample first. Fixed offsets keep every tap in registers.
struct History {
    float x[9];
    PLE_INLINE void append(float current) {
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int j = 0; j < 8; ++j) x[j] = x[j + 1];
        x[8] = current;
    }

    // Only the accepted prefix is visible to the next window. Capture all old samples before overwriting any.
    PLE_INLINE static void commit(float* history, const float* normalized, size_t stride, int kept) {
        History next;
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int j = 0; j < 9; ++j) {
            const int row = kept - 9 + j;
            next.x[j] = row < 0 ? history[kept + j] : normalized[size_t(row) * stride];
        }
#ifdef __CUDACC__
#pragma unroll
#endif
        for (int j = 0; j < 9; ++j) history[j] = next.x[j];
    }
};

#undef PLE_INLINE

}  // namespace basalt::kernels::ple_detail

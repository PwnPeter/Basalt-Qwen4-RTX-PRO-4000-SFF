#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::verify_detail {

// One warp visits eight BF16 values per lane. Specialize only complete rows at the two model widths.
constexpr int weight_steps(int width) {
    return width == 2048 || width == 2560 ? width / (32 * 8) : 0;
}

// A wide tile needs independent accumulators per row. Split only across rows, never within a dot.
constexpr int row_blocks(int rows, int limit) { return (rows + limit - 1) / limit; }

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
void broadcast_column(float* dst, const float* hidden, float embedding, int64_t width, int streams) {
#ifdef __CUDACC__
#pragma unroll 4
#endif
    for (int h = 0; h < streams; ++h) {
        const size_t j = size_t(h) * width;
        dst[j] = hidden ? hidden[j] + embedding : embedding;
    }
}

}  // namespace basalt::kernels::verify_detail

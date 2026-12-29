#include "models/qwen4exp/kernels/verify_rows.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::kernels::verify_detail;

namespace {
bool broadcast(int width, int streams, std::mt19937& rng) {
    constexpr int rows = 3;
    const int stride = width * streams;
    std::vector<float> embedding(rows * width), hidden(rows * stride), out(rows * stride + 1, -1.0f);
    std::uniform_real_distribution<float> rand(-10, 10);
    for (float& x : embedding) x = rand(rng);
    for (float& x : hidden) x = rand(rng);
    embedding[0] = -0.0f;
    for (bool add : {false, true}) {
        for (int t = 0; t < rows; ++t)
            for (int c = 0; c < width; ++c) {
                const int offset = t * stride + c;
                broadcast_column(out.data() + offset, add ? hidden.data() + offset : nullptr,
                                 embedding[t * width + c], width, streams);
            }
        for (int i = 0; i < rows * stride; ++i) {
            const float e = embedding[i / stride * width + i % width];
            const float ref = add ? hidden[i] + e : e;
            if (std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(ref)) return false;
        }
        if (out.back() != -1.0f) return false;
    }
    return true;
}

// The fork across grid.y must cover every output exactly once. Check the per-lane FMA order
// against the generic weight loop, including the last partial tile and both fixed widths.
bool dots(int width, std::mt19937& rng) {
    const int steps = weight_steps(width);
    if (steps != (width == 2048 ? 8 : width == 2560 ? 10 : 0)) return false;
    std::vector<float> x(32 * width), weights(width);
    std::uniform_real_distribution<float> rand(-1, 1);
    for (float& f : x) f = rand(rng);
    for (float& f : weights) f = std::bit_cast<float>(std::bit_cast<uint32_t>(rand(rng)) & 0xffff0000u);
    for (int rows = 1; rows <= 32; ++rows) {
        const int cap = steps == 10 ? 32 : 16;
        int seen[32] = {};
        for (int block = 0; block < row_blocks(rows, cap); ++block)
            for (int j = 0; j < cap && j < rows - block * cap; ++j) {
                const int t = block * cap + j;
                ++seen[t];
                for (int lane = 0; lane < 32; ++lane) {
                    float ref = 0, tiled = 0;
                    for (int c = lane * 8; c < width; c += 256)
                        for (int k = 0; k < 8; ++k)
                            ref = std::fma(weights[c + k], x[t * width + c + k], ref);
                    const int count = steps ? steps : (width / 8 + 31 - lane) / 32;
                    const float* tile = x.data() + block * cap * width;
                    for (int q = 0; q < count; ++q)
                        for (int k = 0; k < 8; ++k) {
                            const int col = 8 * (lane + 32 * q) + k;
                            tiled = std::fma(weights[col], tile[j * width + col], tiled);
                        }
                    if (std::bit_cast<uint32_t>(ref) != std::bit_cast<uint32_t>(tiled)) return false;
                }
            }
        for (int t = 0; t < 32; ++t)
            if (seen[t] != (t < rows)) return false;
    }
    return true;
}
}  // namespace

int main() {
    std::mt19937 rng(173);
    for (int width : {1032, 2048, 2560, 4096}) {
        if (!dots(width, rng)) return 1;
        for (int streams : {1, 2, 4, 5})
            if (!broadcast(width, streams, rng)) return 2;
    }
    std::puts("GDN row coverage, dot order and stream broadcasts matched");
}

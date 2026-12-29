#include "models/qwen4exp/kernels/ple_history.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {
// Compare the running taps and all recoverable prefixes to the original indexed snapshot definition.
bool histories(int width, int rows, int first, std::mt19937& rng) {
    std::vector<float> input(size_t(first + rows) * width), start(size_t(width) * 9);
    std::uniform_real_distribution<float> rand(-2, 2);
    for (auto& f : input) f = rand(rng);
    for (auto& f : start) f = rand(rng);
    const float* current = input.data() + size_t(first) * width;
    for (int c = 0; c < width; ++c) {
        const float* prior = start.data() + c * 9;
        auto at = [&](int t) { return t < 0 ? prior[t + 9] : current[size_t(t) * width + c]; };
        ple_detail::History rolling;
        std::copy_n(prior, 9, rolling.x);
        for (int t = 0; t <= rows; ++t) {
            float accepted[9];
            std::copy_n(prior, 9, accepted);
            ple_detail::History::commit(accepted, current + c, width, t);
            for (int j = 0; j < 9; ++j)
                if (accepted[j] != at(t - 9 + j) || rolling.x[j] != accepted[j]) return false;
            if (t == rows) break;
            const float weights[] = {0.25f, -0.75f, 0.125f, -0.5f};
            float old = 0, now = 0;
            for (int k = 0; k < 4; ++k) {
                old += weights[k] * at(t - 9 + 3 * k);
                now += weights[k] * (k == 3 ? at(t) : rolling.x[3 * k]);
            }
            if (old != now) return false;
            rolling.append(at(t));
        }
    }
    return true;
}

bool residual() {
    // All finite BF16 inputs, including signed zeros and subnormals, and either side of every rounding tie.
    for (uint32_t h = 0; h <= 0xffff; ++h) {
        if ((h & 0x7f80u) == 0x7f80u) continue;
        const float x = std::bit_cast<float>(h << 16);
        if (std::bit_cast<uint32_t>(f32_from_bf16(uint16_t(h))) != (h << 16)) return false;
        for (const uint32_t lo : {0u, 0x7fffu, 0x8000u, 0x8001u, 0xffffu}) {
            const float y = std::bit_cast<float>((h << 16) | lo);
            const uint32_t expected = h + (lo > 0x8000u || (lo == 0x8000u && h % 2));
            if (ple_detail::narrow(y) != expected) return false;
        }
        const float update = 0.375f;
        if (ple_detail::narrow(f32_from_bf16(uint16_t(h)) + update) != bf16_from_f32(x + update)) return false;
    }
    return true;
}
}  // namespace

int main() {
    std::mt19937 rng(173);
    if (!residual()) return 1;
    for (int width : {2048 * 4, 2560 * 4})
        for (int rows : {1, 2, 6, 8, 9, 10, 16, 32})
            for (int start : {0, 3, 11})
                if (!histories(width, rows, start, rng)) return 2;
    std::puts("PLE residual rounding, rolling taps and every accepted prefix matched");
}

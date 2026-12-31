// src/models/qwen4exp/decode/cpu_warm_policy.hpp - host-only candidate ranking for next-layer CPU/SSD expert prefetch.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace basalt::core {

inline constexpr int kWarmExperts = 512;

/// Ranks the top-`max_out` predicted next-layer CPU/SSD misses from router logits `[n_tok][n_expert]`:
/// for each token, takes top-`k` experts (capped at 16), computes normalized softmax weights over them, accumulates
/// weights for every expert not held on CUDA0 (`res0[e] < 0`) or peer GPU (`res1 == nullptr || res1[e] < 0`), and
/// outputs up to `max_out` expert ids sorted by descending summed weight (deterministic tie-break: smaller id first).
/// Note: `out_ids[0]` is identical to the single-best expert chosen by legacy `CpuWarm::warm_select`.
inline int select_warm_candidates(const float* logits, int n_tok, int n_expert, int k,
                                  const int32_t* res0, const int32_t* res1,
                                  int* out_ids, int max_out) {
    if (logits == nullptr || out_ids == nullptr || n_tok <= 0 || n_expert <= 0 || k <= 0 || max_out <= 0) return 0;
    const int NE = std::min(n_expert, kWarmExperts);
    const int K = std::min(k, std::min(16, NE));
    float score[kWarmExperts] = {};
    for (int t = 0; t < n_tok; ++t) {
        const float* lg = logits + (size_t) t * (size_t) n_expert;
        int top[16];
        float val[16];
        int m = 0;
        for (int e = 0; e < NE; ++e) {
            const float v = lg[e];
            if (m == K && v <= val[K - 1]) continue;
            int j = m < K ? m++ : K - 1;
            while (j > 0 && val[j - 1] < v) {
                val[j] = val[j - 1];
                top[j] = top[j - 1];
                --j;
            }
            val[j] = v;
            top[j] = e;
        }
        float w[16];
        float sum = 0.0f;
        for (int j = 0; j < m; ++j) sum += (w[j] = std::exp(val[j] - val[0]));
        if (sum <= 0.0f) continue;
        const float inv = 1.0f / sum;
        for (int j = 0; j < m; ++j) {
            const int e = top[j];
            if ((res0 != nullptr && res0[e] >= 0) || (res1 != nullptr && res1[e] >= 0)) continue;
            score[e] += w[j] * inv;
        }
    }
    int count = 0;
    for (int e = 0; e < NE; ++e) {
        const float s = score[e];
        if (s <= 0.0f) continue;
        if (count == max_out && s <= score[out_ids[max_out - 1]]) continue;
        int j = count < max_out ? count++ : max_out - 1;
        while (j > 0 && score[out_ids[j - 1]] < s) {
            out_ids[j] = out_ids[j - 1];
            --j;
        }
        out_ids[j] = e;
    }
    return count;
}

}  // namespace basalt::core

// Exact short-list sampler for solo or batched windows (up to 128 rows, vocabulary up to 262,144).
#pragma once
#include "basalt/kernels/sampler.hpp"

#include <cstddef>

namespace basalt::kernels {

/// Maximum vocabulary supported by `try_sample_compact` (covers Qwen4 248,320 and Mistral5 262,144).
inline constexpr int kCompactMaxVocab = 262144;
/// Scratch bytes required per row by `try_sample_compact` (8-byte aligned).
inline constexpr size_t kCompactRowScratchBytes = 3072u * sizeof(float);

inline constexpr size_t sample_compact_scratch_bytes(int rows) {
    return rows > 0 ? (size_t) rows * kCompactRowScratchBytes : 0u;
}

// False leaves out untouched. True queues one result per row. After the usual
// device sync a negative result means retry the entire draw with sample_tokens,
// the original logits and the same row counters. Scratch is temporary and 8-byte aligned.
bool try_sample_compact(const float* logits, int rows, int vocab, const SamplerParams& p,
                        int* out, void* scratch, size_t bytes, void* stream);

}  // namespace basalt::kernels

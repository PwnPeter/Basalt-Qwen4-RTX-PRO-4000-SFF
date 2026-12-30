// src/models/qwen4exp/kernels/verify_kernels_rows.cuh - the row kernels of verify_kernels.cu: embedding gather, stream
// broadcast and copies, the PLE histogram, blob fetch, id gather and map, the row top probability and the dense steps.
#pragma once

#include "verify_kernels_common.cuh"
#include "ple_history.hpp"
#include "verify_rows.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {
__global__ void embedding_gather_dev_kernel(const uint8_t* __restrict__ codes, const float* __restrict__ scales,
                                            const float* __restrict__ offsets, const int32_t* __restrict__ tokens,
                                            int64_t n, int code_bits, int code_bias, int group_elems,
                                            unsigned long long row_codes, unsigned long long row_groups,
                                            float* __restrict__ out) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned long long token = (unsigned long long) tokens[t];
    const uint8_t* c = codes + token * row_codes;
    const float* sc = scales + token * row_groups;
    const float* of = offsets ? offsets + token * row_groups : nullptr;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (c[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), sc[group]);
    out[(size_t) t * n + i] = __fadd_rn(product, of ? of[group] : 0.0f);
}

__global__ void broadcast_streams_kernel(const float* __restrict__ x, float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    verify_detail::broadcast_column(R + (size_t) t * n * hc + i, nullptr, x[(size_t) t * n + i], n, hc);
}

__global__ void __launch_bounds__(256) broadcast_streams_v4_kernel(const float4* __restrict__ x,
                                                                   float4* __restrict__ R, int64_t n4, int hc) {
    const int t = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n4) return;
    const float4 v = x[(size_t) t * (size_t) n4 + (size_t) c];
    float4* dst = R + (size_t) t * (size_t) hc * (size_t) n4 + (size_t) c;
    for (int k = 0; k < hc; ++k) dst[(size_t) k * (size_t) n4] = v;
}

__global__ void __launch_bounds__(256) copy_indexed_v4_kernel(float4* __restrict__ dst, const float4* __restrict__ src,
                                                              int64_t stride4, const int32_t* __restrict__ index,
                                                              int64_t n4) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * (size_t) stride4 + (size_t) i];
}

__global__ void copy_indexed_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t stride,
                                    const int32_t* __restrict__ index, int64_t n) {
    const int idx = *index;
    if (idx < 0) return;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[(size_t) idx * stride + i];
}

__device__ __forceinline__ void commit_history(float* const* slots, const float* normalized, const SegRow& r,
                                                int64_t n, int64_t c) {
    if (r.slot < 0 || r.j != 0 || r.n_keep <= 0 || c >= n) return;
    ple_detail::History::commit(slots[r.slot] + c * 9, normalized + r.row0 * n + c, n, r.n_keep);
}

__global__ void ple_hist_commit_kernel(float* const* slots, const float* normalized, const SegRow* rows, int64_t n) {
    commit_history(slots, normalized, rows[blockIdx.y], n, (int64_t) blockIdx.x * blockDim.x + threadIdx.x);
}

__global__ void fetch_blobs_kernel(const unsigned long long* __restrict__ src, const int32_t* __restrict__ n,
                                   uint4* __restrict__ dst, long long per) {
    const long long total = (long long) *n * per;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += (long long) gridDim.x * blockDim.x) {
        const long long k = i / per, off = i - k * per;
        dst[i] = ((const uint4*) src[k])[off];
    }
}

__global__ void rebase_ptrs_kernel(unsigned long long* ptr, const int32_t* n, unsigned long long base, long long bytes) {
    const int count = *n;
    for (int k = (int) threadIdx.x; k < count; k += (int) blockDim.x)
        ptr[k] = base + (unsigned long long) k * (unsigned long long) bytes;
}

__global__ void add_streams_broadcast_kernel(const float* __restrict__ h, const float* __restrict__ e,
                                             float* __restrict__ R, int64_t n, int hc) {
    const int t = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t offset = (size_t) t * n * hc + i;
    verify_detail::broadcast_column(R + offset, h + offset, e[(size_t) t * n + i], n, hc);
}

__global__ void __launch_bounds__(256) add_streams_broadcast_v4_kernel(const float4* __restrict__ h,
                                                                       const float4* __restrict__ e,
                                                                       float4* __restrict__ R, int64_t n4, int hc) {
    const int t = blockIdx.y;
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n4) return;
    const float4 ev = e[(size_t) t * (size_t) n4 + (size_t) c];
    const float4* src = h + (size_t) t * (size_t) hc * (size_t) n4 + (size_t) c;
    float4* dst = R + (size_t) t * (size_t) hc * (size_t) n4 + (size_t) c;
    for (int k = 0; k < hc; ++k) {
        const float4 hv = src[(size_t) k * (size_t) n4];
        dst[(size_t) k * (size_t) n4] = make_float4(hv.x + ev.x, hv.y + ev.y, hv.z + ev.z, hv.w + ev.w);
    }
}

__global__ void ident_hits_kernel(const int32_t* __restrict__ ids, int n, int32_t* __restrict__ slot,
                                  int32_t* __restrict__ dst, int32_t* __restrict__ count) {
    const int i = threadIdx.x;
    if (i < n) { slot[i] = ids[i]; dst[i] = i; }
    if (i == 0) *count = n;
}

__global__ void dense_steps_kernel(const int32_t* __restrict__ cells, int n, int32_t* __restrict__ steps) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const int c = cells[i];
    steps[i * 4 + 0] = c;
    steps[i * 4 + 1] = c + 1;
    steps[i * 4 + 2] = (c + 1) / 4;
    steps[i * 4 + 3] = c + 1;
}

}  // namespace
}  // namespace basalt::kernels

// src/models/qwen4exp/kernels/dmtp_ops.cu - see include/basalt/models/qwen4exp/kernels/dmtp_ops.hpp.
#include "basalt/models/qwen4exp/kernels/dmtp_ops.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kHeld = 16;   // values a thread holds of a row: rows up to 4096 wide
constexpr int kHeld4 = kHeld / 4;
constexpr int kMaxHc = 64;

__host__ __device__ __forceinline__ int blocks_for(int64_t n) { return (int) ((n + kThreads - 1) / kThreads); }
inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Coherent L1/L2 global loads for PDL-dependent producer activations: asm volatile prevents ptxas from hoisting
// loads above pdl_wait() or emitting non-coherent LDG.CONSTANT instructions on SM 12.0a Blackwell.
__device__ __forceinline__ float ldca_f32(const float* p) {
    float v;
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ float4 ldca_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

// Vectorized 128-bit float4 row sum of squares (0 spills, PDL-safe coherent loads, row-independent).
__device__ __forceinline__ float row_sum_sq_f4(const float* row, int n4, float4 (&v)[kHeld4]) {
    __shared__ float red[kThreads / 32];
    const int tid = threadIdx.x;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kHeld4; ++j) {
        const int idx = j * kThreads + tid;
        const float4 val = idx < n4 ? ldca_f4(row4 + idx) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        v[j] = val;
        ss = fmaf(val.x, val.x, ss);
        ss = fmaf(val.y, val.y, ss);
        ss = fmaf(val.z, val.z, ss);
        ss = fmaf(val.w, val.w, ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) t += red[w];
    return t;
}

// A row's sum of squares: thread ti holds the values ti + j * kThreads (j < kHeld), returned in `v`; the block's
// reduction: warp butterflies, then the lanes' sums added in warp order.
__device__ __forceinline__ float row_sum_sq(const float* row, int n, float (&v)[kHeld]) {
    __shared__ float red[kThreads / 32];
    const int tid = threadIdx.x;
    float ss = 0.0f;
    for (int j = 0; j < kHeld; ++j) {
        v[j] = j * kThreads + tid < n ? ldca_f32(row + j * kThreads + tid) : 0.0f;
        ss = fmaf(v[j], v[j], ss);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) t += red[w];
    return t;
}

__device__ __forceinline__ void block_init_stage(const float* emb, const float* delta, int t1_slot, int hc, int64_t N, float* x,
                                                 int bi, int ti) {
    const int cols = (int) ((N + kThreads - 1) / kThreads);
    const int64_t row = bi / (hc * cols), i = (bi / cols) % hc, c0 = (int64_t) (bi % cols) * kThreads + ti;
    if (c0 >= N) return;
    x[row * (int64_t) hc * N + (int64_t) i * N + c0] =
        ldca_f32(emb + row * N + c0) + (row == t1_slot ? ldca_f32(delta + c0) : 0.0f);
}

__global__ void __launch_bounds__(kThreads) block_init_kernel_f4(const float* __restrict__ emb,
                                                                  const float* __restrict__ delta, int t1_slot, int hc,
                                                                  int64_t N4, float* __restrict__ x) {
    pdl_wait();
    pdl_launch_dependents();
    const int cols = (int) ((N4 + kThreads - 1) / kThreads);
    const int bi = (int) blockIdx.x, ti = (int) threadIdx.x;
    const int64_t row = bi / (hc * cols), i = (bi / cols) % hc, c4 = (int64_t) (bi % cols) * kThreads + ti;
    if (c4 >= N4) return;
    float4 e = ldca_f4(reinterpret_cast<const float4*>(emb) + row * N4 + c4);
    if (row == t1_slot) {
        const float4 d = ldca_f4(reinterpret_cast<const float4*>(delta) + c4);
        e.x += d.x; e.y += d.y; e.z += d.z; e.w += d.w;
    }
    reinterpret_cast<float4*>(x)[row * (int64_t) hc * N4 + (int64_t) i * N4 + c4] = e;
}

__global__ void __launch_bounds__(kThreads) block_init_kernel(const float* emb, const float* delta, int t1_slot, int hc,
                                                               int64_t N, float* x) {
    pdl_wait();
    pdl_launch_dependents();
    block_init_stage(emb, delta, t1_slot, hc, N, x, (int) blockIdx.x, (int) threadIdx.x);
}

__global__ void __launch_bounds__(kThreads) hc_norm_kernel_f4(const float* __restrict__ x, const float* __restrict__ gamma,
                                                              float eps, int hc, int64_t N, float* __restrict__ xhat) {
    pdl_wait();
    const int s = (int) blockIdx.x, ti = (int) threadIdx.x;
    const int n4 = (int) (N >> 2);
    const int64_t base4 = (int64_t) s * n4, gb4 = (int64_t) (s % hc) * n4;
    float4 v[kHeld4];
    const float inv = rsqrtf(row_sum_sq_f4(x + (int64_t) s * N, n4, v) / (float) N + eps);
    pdl_launch_dependents();
    const float4* g4 = reinterpret_cast<const float4*>(gamma) + gb4;
    float4* o4 = reinterpret_cast<float4*>(xhat) + base4;
#pragma unroll
    for (int j = 0; j < kHeld4; ++j) {
        const int idx = j * kThreads + ti;
        if (idx < n4) {
            const float4 gm = g4[idx];
            o4[idx] = make_float4(v[j].x * inv * (1.0f + gm.x), v[j].y * inv * (1.0f + gm.y),
                                  v[j].z * inv * (1.0f + gm.z), v[j].w * inv * (1.0f + gm.w));
        }
    }
}

__device__ __forceinline__ void hc_norm_stage(const float* x, const float* gamma, float eps, int hc, int64_t N, float* xhat,
                                              int s, int ti) {
    const int64_t base = (int64_t) s * N, gb = (int64_t) (s % hc) * N;   // gamma: per stream column, every row the same
    float v[kHeld];
    const float inv = rsqrtf(row_sum_sq(x + base, (int) N, v) / (float) N + eps);
    pdl_launch_dependents();
    for (int j = 0; j < kHeld; ++j)
        if (j * kThreads + ti < N) xhat[base + j * kThreads + ti] = v[j] * inv * (1.0f + gamma[gb + j * kThreads + ti]);
}

__global__ void __launch_bounds__(kThreads) hc_norm_kernel(const float* x, const float* gamma, float eps, int hc,
                                                           int64_t N, float* xhat) {
    pdl_wait();
    hc_norm_stage(x, gamma, eps, hc, N, xhat, (int) blockIdx.x, (int) threadIdx.x);
}

__device__ __forceinline__ float gate_pre_silu(float a, float inv_hc) {
    const float v = a * inv_hc;
    return v / (1.0f + expf(-v));
}

__global__ void __launch_bounds__(kThreads) gate_pre_kernel_f4(const float4* __restrict__ z, int hc,
                                                               float4* __restrict__ out, int64_t n4) {
    pdl_wait();
    pdl_launch_dependents();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float inv_hc = 1.0f / (float) hc;
    const float4 zv = ldca_f4(z + i);
    out[i] = make_float4(gate_pre_silu(zv.x, inv_hc), gate_pre_silu(zv.y, inv_hc),
                         gate_pre_silu(zv.z, inv_hc), gate_pre_silu(zv.w, inv_hc));
}

__device__ __forceinline__ void gate_pre_stage(const float* z, int hc, float* out, int64_t i) {
    const float v = ldca_f32(z + i) / (float) hc;
    out[i] = v / (1.0f + expf(-v));
}

__global__ void __launch_bounds__(kThreads) gate_pre_kernel(const float* z, int hc, float* out, int64_t n) {
    pdl_wait();
    pdl_launch_dependents();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate_pre_stage(z, hc, out, i);
}

__global__ void __launch_bounds__(kThreads) mix_mean_kernel_f4(const float* __restrict__ w, const float* __restrict__ xhat,
                                                               int hc, int64_t N4, float* __restrict__ mixed, int64_t n4) {
    pdl_wait();
    pdl_launch_dependents();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const int64_t t = i / N4, c4 = i - t * N4;
    const float4* w4 = reinterpret_cast<const float4*>(w) + t * (int64_t) hc * N4 + c4;
    const float4* x4 = reinterpret_cast<const float4*>(xhat) + t * (int64_t) hc * N4 + c4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < hc; ++k) {
        const float4 wv = ldca_f4(w4 + (int64_t) k * N4);
        const float4 xv = ldca_f4(x4 + (int64_t) k * N4);
        s.x = fmaf(1.0f / (1.0f + expf(-wv.x)), xv.x, s.x);
        s.y = fmaf(1.0f / (1.0f + expf(-wv.y)), xv.y, s.y);
        s.z = fmaf(1.0f / (1.0f + expf(-wv.z)), xv.z, s.z);
        s.w = fmaf(1.0f / (1.0f + expf(-wv.w)), xv.w, s.w);
    }
    const float inv_hc = 1.0f / (float) hc;
    reinterpret_cast<float4*>(mixed)[i] = make_float4(s.x * inv_hc, s.y * inv_hc, s.z * inv_hc, s.w * inv_hc);
}

__device__ __forceinline__ void mix_mean_stage(const float* w, const float* xhat, int hc, int64_t N, float* mixed, int64_t i) {
    const int64_t t = i / N, c = i % N;
    float s = 0.0f;
    for (int k = 0; k < hc; ++k) {
        const int64_t j = t * (int64_t) hc * N + (int64_t) k * N + c;
        const float v = ldca_f32(w + j);
        s = fmaf(1.0f / (1.0f + expf(-v)), ldca_f32(xhat + j), s);
    }
    mixed[i] = s / (float) hc;
}

__global__ void __launch_bounds__(kThreads) mix_mean_kernel(const float* w, const float* xhat, int hc, int64_t N,
                                                            float* mixed, int64_t n) {
    pdl_wait();
    pdl_launch_dependents();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) mix_mean_stage(w, xhat, hc, N, mixed, i);
}

__device__ __forceinline__ float bf16f(uint16_t u) { return __uint_as_float((uint32_t) u << 16); }

// One block a row.  inj null: the hc inject products are formed here, B's stream i against xhat[t] (a thread's strided
// share, a warp's butterfly, the warps in order); else they are inj[t].
__device__ __forceinline__ void hc_combine_stage(float* x, const float* y, const float* xhat, const float* inj,
                                                 const uint16_t* b, int hc, int64_t N, float clamp_abs, int64_t t, int ti) {
    __shared__ float gate[kMaxHc];
    __shared__ float red[kThreads / 32];
    const float* xr = xhat + t * (int64_t) hc * N;
    if (inj == nullptr) {
        for (int i = 0; i < hc; ++i) {
            float s = 0.0f;
            for (int64_t c = ti; c < N; c += kThreads)
                s = fmaf(bf16f(b[(int64_t) i * N + c]), ldca_f32(xr + i * N + c), s);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if ((ti & 31) == 0) red[ti >> 5] = s;
            __syncthreads();
            if (ti == 0) {
                float u = 0.0f;
                for (int w = 0; w < kThreads / 32; ++w) u += red[w];
                gate[i] = u;
            }
            __syncthreads();
        }
    } else if (ti < hc) {
        gate[ti] = ldca_f32(inj + t * hc + ti);
    }
    __syncthreads();
    pdl_launch_dependents();
    for (int64_t c = ti; c < N; c += kThreads) {
        float yv = ldca_f32(y + t * N + c);
        if (clamp_abs > 0.0f) yv = fminf(fmaxf(yv, -clamp_abs), clamp_abs);
        for (int i = 0; i < hc; ++i) {
            const float g = 2.0f / (1.0f + expf(-gate[i] / (float) hc));
            float* p = x + t * (int64_t) hc * N + (int64_t) i * N + c;
            *p = fmaf(g, yv, ldca_f32(p));
        }
    }
}

__global__ void __launch_bounds__(kThreads) hc_combine_kernel_f4(float* __restrict__ x, const float* __restrict__ y,
                                                                  const float* __restrict__ xhat, const float* __restrict__ inj,
                                                                  const uint16_t* __restrict__ b, int hc, int64_t N,
                                                                  float clamp_abs) {
    pdl_wait();
    __shared__ float gate[kMaxHc];
    __shared__ float red[kThreads / 32];
    const int64_t t = (int64_t) blockIdx.x;
    const int ti = (int) threadIdx.x;
    const int64_t N4 = N >> 2;
    if (inj == nullptr) {
        const float4* xr4 = reinterpret_cast<const float4*>(xhat + t * (int64_t) hc * N);
        for (int i = 0; i < hc; ++i) {
            const uint2* b4 = reinterpret_cast<const uint2*>(b + (int64_t) i * N);
            float s = 0.0f;
            for (int64_t c4 = ti; c4 < N4; c4 += kThreads) {
                const uint2 bw = b4[c4];
                const float4 xv = ldca_f4(xr4 + (int64_t) i * N4 + c4);
                s = fmaf(bf16f((uint16_t) bw.x), xv.x, s);
                s = fmaf(bf16f((uint16_t) (bw.x >> 16)), xv.y, s);
                s = fmaf(bf16f((uint16_t) bw.y), xv.z, s);
                s = fmaf(bf16f((uint16_t) (bw.y >> 16)), xv.w, s);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
            if ((ti & 31) == 0) red[ti >> 5] = s;
            __syncthreads();
            if (ti == 0) {
                float u = 0.0f;
#pragma unroll
                for (int w = 0; w < kThreads / 32; ++w) u += red[w];
                gate[i] = 2.0f / (1.0f + expf(-u / (float) hc));
            }
            __syncthreads();
        }
    } else if (ti < hc) {
        gate[ti] = 2.0f / (1.0f + expf(-ldca_f32(inj + t * hc + ti) / (float) hc));
    }
    __syncthreads();
    pdl_launch_dependents();
    const float4* y4 = reinterpret_cast<const float4*>(y + t * N);
    float4* x4 = reinterpret_cast<float4*>(x + t * (int64_t) hc * N);
    for (int64_t c4 = ti; c4 < N4; c4 += kThreads) {
        float4 yv = ldca_f4(y4 + c4);
        if (clamp_abs > 0.0f) {
            yv.x = fminf(fmaxf(yv.x, -clamp_abs), clamp_abs);
            yv.y = fminf(fmaxf(yv.y, -clamp_abs), clamp_abs);
            yv.z = fminf(fmaxf(yv.z, -clamp_abs), clamp_abs);
            yv.w = fminf(fmaxf(yv.w, -clamp_abs), clamp_abs);
        }
        for (int i = 0; i < hc; ++i) {
            const float g = gate[i];
            float4* p = x4 + (int64_t) i * N4 + c4;
            float4 xv = ldca_f4(p);
            xv.x = fmaf(g, yv.x, xv.x);
            xv.y = fmaf(g, yv.y, xv.y);
            xv.z = fmaf(g, yv.z, xv.z);
            xv.w = fmaf(g, yv.w, xv.w);
            *p = xv;
        }
    }
}

__global__ void __launch_bounds__(kThreads) hc_combine_kernel(float* x, const float* y, const float* xhat, const float* inj,
                                                               const uint16_t* b, int hc, int64_t N, float clamp_abs) {
    pdl_wait();
    hc_combine_stage(x, y, xhat, inj, b, hc, N, clamp_abs, (int64_t) blockIdx.x, (int) threadIdx.x);
}

// Fused gated residual combine + next sublayer zero-centered RMSNorm: one block per (row t, stream i).
// Eliminates re-reading x from global/L2 between hc_combine_inj and hc_norm while preserving exact FP32 rounding
// and warp-reduction order (0 register spills at 256 threads/block).
__global__ void __launch_bounds__(kThreads) hc_combine_inj_norm_kernel_f4(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, const float* __restrict__ gamma,
    float eps, int hc, int64_t N, float clamp_abs, float* __restrict__ xhat) {
    pdl_wait();
    __shared__ float red[kThreads / 32];
    const int s = (int) blockIdx.x;
    const int ti = (int) threadIdx.x;
    const int t = s / hc;
    const int i = s - t * hc;
    const int n4 = (int) (N >> 2);
    const float g = 2.0f / (1.0f + expf(-ldca_f32(inj + (int64_t) t * hc + i) / (float) hc));
    float4* x4 = reinterpret_cast<float4*>(x) + (int64_t) s * n4;
    const float4* y4 = reinterpret_cast<const float4*>(y) + (int64_t) t * n4;
    float4 v[kHeld4];
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kHeld4; ++j) {
        const int idx = j * kThreads + ti;
        if (idx < n4) {
            float4 yv = ldca_f4(y4 + idx);
            if (clamp_abs > 0.0f) {
                yv.x = fminf(fmaxf(yv.x, -clamp_abs), clamp_abs);
                yv.y = fminf(fmaxf(yv.y, -clamp_abs), clamp_abs);
                yv.z = fminf(fmaxf(yv.z, -clamp_abs), clamp_abs);
                yv.w = fminf(fmaxf(yv.w, -clamp_abs), clamp_abs);
            }
            float4 xv = ldca_f4(x4 + idx);
            xv.x = fmaf(g, yv.x, xv.x);
            xv.y = fmaf(g, yv.y, xv.y);
            xv.z = fmaf(g, yv.z, xv.z);
            xv.w = fmaf(g, yv.w, xv.w);
            x4[idx] = xv;
            v[j] = xv;
            ss = fmaf(xv.x, xv.x, ss);
            ss = fmaf(xv.y, xv.y, ss);
            ss = fmaf(xv.z, xv.z, ss);
            ss = fmaf(xv.w, xv.w, ss);
        } else {
            v[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((ti & 31) == 0) red[ti >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) total += red[w];
    const float inv = rsqrtf(total / (float) N + eps);
    pdl_launch_dependents();
    const float4* g4 = reinterpret_cast<const float4*>(gamma) + (int64_t) i * n4;
    float4* o4 = reinterpret_cast<float4*>(xhat) + (int64_t) s * n4;
#pragma unroll
    for (int j = 0; j < kHeld4; ++j) {
        const int idx = j * kThreads + ti;
        if (idx < n4) {
            const float4 gm = g4[idx];
            o4[idx] = make_float4(v[j].x * inv * (1.0f + gm.x), v[j].y * inv * (1.0f + gm.y),
                                  v[j].z * inv * (1.0f + gm.z), v[j].w * inv * (1.0f + gm.w));
        }
    }
}

__global__ void __launch_bounds__(kThreads) hc_combine_inj_norm_kernel(
    float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, const float* __restrict__ gamma,
    float eps, int hc, int64_t N, float clamp_abs, float* __restrict__ xhat) {
    pdl_wait();
    __shared__ float red[kThreads / 32];
    const int s = (int) blockIdx.x;
    const int ti = (int) threadIdx.x;
    const int t = s / hc;
    const int i = s - t * hc;
    const float g = 2.0f / (1.0f + expf(-ldca_f32(inj + (int64_t) t * hc + i) / (float) hc));
    float* xs = x + (int64_t) s * N;
    const float* yt = y + (int64_t) t * N;
    float v[kHeld];
    float ss = 0.0f;
    for (int j = 0; j < kHeld; ++j) {
        const int64_t c = (int64_t) j * kThreads + ti;
        if (c < N) {
            float yv = ldca_f32(yt + c);
            if (clamp_abs > 0.0f) yv = fminf(fmaxf(yv, -clamp_abs), clamp_abs);
            const float xv = fmaf(g, yv, ldca_f32(xs + c));
            xs[c] = xv;
            v[j] = xv;
            ss = fmaf(xv, xv, ss);
        } else {
            v[j] = 0.0f;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if ((ti & 31) == 0) red[ti >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int w = 0; w < kThreads / 32; ++w) total += red[w];
    const float inv = rsqrtf(total / (float) N + eps);
    pdl_launch_dependents();
    const float* gs = gamma + (int64_t) i * N;
    float* os = xhat + (int64_t) s * N;
    for (int j = 0; j < kHeld; ++j) {
        const int64_t c = (int64_t) j * kThreads + ti;
        if (c < N) os[c] = v[j] * inv * (1.0f + gs[c]);
    }
}

__global__ void __launch_bounds__(kThreads) conditioner_norm_kernel_f4(const float* __restrict__ h,
                                                                       const float* __restrict__ gamma, float eps,
                                                                       int64_t N, float* __restrict__ out) {
    pdl_wait();
    const int ti = (int) threadIdx.x, n4 = (int) (N >> 2);
    float4 v[kHeld4];
    const float inv = rsqrtf(row_sum_sq_f4(h, n4, v) / (float) N + eps);
    pdl_launch_dependents();
    const float4* g4 = reinterpret_cast<const float4*>(gamma);
    float4* o4 = reinterpret_cast<float4*>(out);
#pragma unroll
    for (int j = 0; j < kHeld4; ++j) {
        const int idx = j * kThreads + ti;
        if (idx < n4) {
            const float4 gm = g4[idx];
            o4[idx] = make_float4(v[j].x * inv * gm.x, v[j].y * inv * gm.y, v[j].z * inv * gm.z, v[j].w * inv * gm.w);
        }
    }
}

__device__ __forceinline__ void conditioner_norm_stage(const float* h, const float* gamma, float eps, int64_t N, float* out,
                                                       int ti) {
    float v[kHeld];
    const float inv = rsqrtf(row_sum_sq(h, (int) N, v) / (float) N + eps);
    pdl_launch_dependents();
    for (int j = 0; j < kHeld; ++j)
        if (j * kThreads + ti < N) out[j * kThreads + ti] = v[j] * inv * gamma[j * kThreads + ti];
}

__global__ void __launch_bounds__(kThreads) conditioner_norm_kernel(const float* h, const float* gamma, float eps, int64_t N,
                                                                    float* out) {
    pdl_wait();
    conditioner_norm_stage(h, gamma, eps, N, out, (int) threadIdx.x);
}

void shape(bool ok) {
    if (!ok) {
        basalt::log::error("basalt", "dmtp_ops: a row wider than 4096, or more than 64 streams");
        std::abort();
    }
}

}  // namespace

void dmtp_block_init(const float* emb, const float* delta, int t1_slot, int T, int hc, int64_t N, float* x, void* stream) {
    shape(N >= kThreads && N % kThreads == 0 && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(emb) && aligned16(delta) && aligned16(x)) {
        const int64_t N4 = N >> 2;
        launch_pdl(block_init_kernel_f4, dim3((unsigned) (T * hc * (unsigned) ((N4 + kThreads - 1) / kThreads))),
                   dim3(kThreads), 0, cs, emb, delta, t1_slot, hc, N4, x);
        return;
    }
    launch_pdl(block_init_kernel, dim3((unsigned) (T * hc * (unsigned) ((N + kThreads - 1) / kThreads))),
               dim3(kThreads), 0, cs, emb, delta, t1_slot, hc, N, x);
}

void dmtp_hc_norm(const float* x, const float* gamma, float eps, int T, int hc, int64_t N, float* xhat, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(x) && aligned16(gamma) && aligned16(xhat)) {
        launch_pdl(hc_norm_kernel_f4, dim3((unsigned) (T * hc)), dim3(kThreads), 0, cs, x, gamma, eps, hc, N, xhat);
        return;
    }
    launch_pdl(hc_norm_kernel, dim3((unsigned) (T * hc)), dim3(kThreads), 0, cs, x, gamma, eps, hc, N, xhat);
}

void dmtp_gate_pre(const float* z, int T, int64_t lowrank, int hc, float* out, void* stream) {
    const int64_t n = (int64_t) T * lowrank;
    if (n <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((n & 3) == 0 && aligned16(z) && aligned16(out)) {
        const int64_t n4 = n >> 2;
        launch_pdl(gate_pre_kernel_f4, dim3((unsigned) blocks_for(n4)), dim3(kThreads), 0, cs,
                   reinterpret_cast<const float4*>(z), hc, reinterpret_cast<float4*>(out), n4);
        return;
    }
    launch_pdl(gate_pre_kernel, dim3((unsigned) blocks_for(n)), dim3(kThreads), 0, cs, z, hc, out, n);
}

void dmtp_mix_mean(const float* w, const float* xhat, int T, int hc, int64_t N, float* mixed, void* stream) {
    shape(hc >= 1 && hc <= kMaxHc);
    const int64_t n = (int64_t) T * N;
    if (n <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(w) && aligned16(xhat) && aligned16(mixed)) {
        const int64_t N4 = N >> 2, n4 = (int64_t) T * N4;
        launch_pdl(mix_mean_kernel_f4, dim3((unsigned) blocks_for(n4)), dim3(kThreads), 0, cs, w, xhat, hc, N4, mixed, n4);
        return;
    }
    launch_pdl(mix_mean_kernel, dim3((unsigned) blocks_for(n)), dim3(kThreads), 0, cs, w, xhat, hc, N, mixed, n);
}

void dmtp_hc_combine(float* x, const float* y, const float* xhat, const uint16_t* b_inject, int T, int hc, int64_t N,
                     float clamp_abs, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(x) && aligned16(y) && aligned16(xhat) &&
        (reinterpret_cast<uintptr_t>(b_inject) & 7u) == 0) {
        launch_pdl(hc_combine_kernel_f4, dim3((unsigned) T), dim3(kThreads), 0, cs, x, y, xhat, (const float*) nullptr,
                   b_inject, hc, N, clamp_abs);
        return;
    }
    launch_pdl(hc_combine_kernel, dim3((unsigned) T), dim3(kThreads), 0, cs, x, y, xhat, (const float*) nullptr,
               b_inject, hc, N, clamp_abs);
}

void dmtp_hc_combine_inj(float* x, const float* y, const float* inj, int T, int hc, int64_t N, float clamp_abs,
                         void* stream) {
    shape(hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(x) && aligned16(y)) {
        launch_pdl(hc_combine_kernel_f4, dim3((unsigned) T), dim3(kThreads), 0, cs, x, y, (const float*) nullptr, inj,
                   (const uint16_t*) nullptr, hc, N, clamp_abs);
        return;
    }
    launch_pdl(hc_combine_kernel, dim3((unsigned) T), dim3(kThreads), 0, cs, x, y, (const float*) nullptr, inj,
               (const uint16_t*) nullptr, hc, N, clamp_abs);
}

void dmtp_hc_combine_inj_norm(float* x, const float* y, const float* inj, const float* gamma, float eps, int T, int hc,
                              int64_t N, float clamp_abs, float* xhat, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads && hc >= 1 && hc <= kMaxHc);
    if (T <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(x) && aligned16(y) && aligned16(gamma) && aligned16(xhat)) {
        launch_pdl(hc_combine_inj_norm_kernel_f4, dim3((unsigned) (T * hc)), dim3(kThreads), 0, cs, x, y, inj, gamma,
                   eps, hc, N, clamp_abs, xhat);
        return;
    }
    launch_pdl(hc_combine_inj_norm_kernel, dim3((unsigned) (T * hc)), dim3(kThreads), 0, cs, x, y, inj, gamma, eps, hc,
               N, clamp_abs, xhat);
}

void dmtp_conditioner_norm(const float* h, const float* gamma, float eps, int64_t N, float* out, void* stream) {
    shape(N >= 1 && N <= kHeld * kThreads);
    const cudaStream_t cs = (cudaStream_t) stream;
    if ((N & 3) == 0 && aligned16(h) && aligned16(gamma) && aligned16(out)) {
        launch_pdl(conditioner_norm_kernel_f4, dim3(1), dim3(kThreads), 0, cs, h, gamma, eps, N, out);
        return;
    }
    launch_pdl(conditioner_norm_kernel, dim3(1), dim3(kThreads), 0, cs, h, gamma, eps, N, out);
}

}  // namespace basalt::kernels

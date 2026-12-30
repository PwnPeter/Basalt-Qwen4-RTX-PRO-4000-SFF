// src/models/qwen4exp/kernels/dflash2_tap.cu - see include/basalt/models/qwen4exp/kernels/dflash2_tap.hpp.
#include "basalt/models/qwen4exp/kernels/dflash2_tap.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 128;

__device__ __forceinline__ float4 ldca_v4(const float4* p) {
    float4 v;
    asm volatile("ld.global.ca.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ ushort4 ldca_v4(const ushort4* p) {
    uint2 u;
    asm volatile("ld.global.ca.v2.u32 {%0,%1}, [%2];" : "=r"(u.x), "=r"(u.y) : "l"(p));
    return make_ushort4((unsigned short) (u.x & 0xffffu), (unsigned short) (u.x >> 16),
                        (unsigned short) (u.y & 0xffffu), (unsigned short) (u.y >> 16));
}

__device__ __forceinline__ float4 widen(float4 v) { return v; }
__device__ __forceinline__ float4 widen(ushort4 v) {
    return make_float4(f32_from_bf16(v.x), f32_from_bf16(v.y), f32_from_bf16(v.z), f32_from_bf16(v.w));
}

__device__ __forceinline__ unsigned short narrow(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }

__device__ __forceinline__ uint4 pack_bf16x8(float4 a, float4 b, float inv) {
    const unsigned x0 = (unsigned) narrow(a.x * inv) | ((unsigned) narrow(a.y * inv) << 16);
    const unsigned x1 = (unsigned) narrow(a.z * inv) | ((unsigned) narrow(a.w * inv) << 16);
    const unsigned x2 = (unsigned) narrow(b.x * inv) | ((unsigned) narrow(b.y * inv) << 16);
    const unsigned x3 = (unsigned) narrow(b.z * inv) | ((unsigned) narrow(b.w * inv) << 16);
    return make_uint4(x0, x1, x2, x3);
}

// Columns 4c .. 4c + 3 of row r.
template <typename V4>
__device__ __forceinline__ void tap_stage(const V4* __restrict__ R, int hc, int n4, ushort4* __restrict__ out, int64_t ld4,
                                          int64_t r, int c) {
    if (c >= n4) return;
    const V4* row = R + r * hc * n4;
    float4 s = widen(ldca_v4(row + c));
    for (int k = 1; k < hc; ++k) {
        const float4 v = widen(ldca_v4(row + (int64_t) k * n4 + c));
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    const float inv = 1.0f / (float) hc;
    out[r * ld4 + c] = make_ushort4(narrow(s.x * inv), narrow(s.y * inv), narrow(s.z * inv), narrow(s.w * inv));
}

template <typename V4>
__global__ void __launch_bounds__(kThreads) tap_kernel(const V4* __restrict__ R, int hc, int n4,
                                                       ushort4* __restrict__ out, int64_t ld4) {
    pdl_wait();
    pdl_launch_dependents();
    tap_stage(R, hc, n4, out, ld4, blockIdx.y, (int) (blockIdx.x * blockDim.x + threadIdx.x));
}

// Vectorized 8-column hc=4 tap: 2x coherent V4 loads per stream + single 128-bit coalesced BF16 uint4 store.
template <typename V4>
__global__ void __launch_bounds__(kThreads) tap_hc4_v8_kernel(const V4* __restrict__ R, int n8,
                                                              uint4* __restrict__ out, int64_t ld8) {
    pdl_wait();
    pdl_launch_dependents();
    const int c8 = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c8 >= n8) return;
    const int64_t r = blockIdx.y;
    const int64_t n4 = (int64_t) n8 * 2;
    const int64_t c4 = (int64_t) c8 * 2;
    const V4* row = R + r * 4 * n4;
    float4 sa = widen(ldca_v4(row + c4));
    float4 sb = widen(ldca_v4(row + c4 + 1));
#pragma unroll
    for (int k = 1; k < 4; ++k) {
        const float4 va = widen(ldca_v4(row + (int64_t) k * n4 + c4));
        const float4 vb = widen(ldca_v4(row + (int64_t) k * n4 + c4 + 1));
        sa.x += va.x; sa.y += va.y; sa.z += va.z; sa.w += va.w;
        sb.x += vb.x; sb.y += vb.y; sb.z += vb.z; sb.w += vb.w;
    }
    constexpr float kInv4 = 0.25f;
    out[r * ld8 + c8] = pack_bf16x8(sa, sb, kInv4);
}

template <typename V4>
__global__ void __launch_bounds__(kThreads) tap_hc4_kernel(const V4* __restrict__ R, int n4,
                                                           ushort4* __restrict__ out, int64_t ld4) {
    pdl_wait();
    pdl_launch_dependents();
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= n4) return;
    const int64_t r = blockIdx.y;
    const V4* row = R + r * 4 * n4;
    float4 s = widen(ldca_v4(row + c));
#pragma unroll
    for (int k = 1; k < 4; ++k) {
        const float4 v = widen(ldca_v4(row + (int64_t) k * n4 + c));
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }
    constexpr float kInv4 = 0.25f;
    out[r * ld4 + c] = make_ushort4(narrow(s.x * kInv4), narrow(s.y * kInv4), narrow(s.z * kInv4), narrow(s.w * kInv4));
}

template <typename V4>
void launch(const void* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream) {
    if (rows <= 0) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (hc == 4 && (n & 7) == 0 && (ld_out & 7) == 0 && (reinterpret_cast<uintptr_t>(out) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(R) & (sizeof(V4) - 1)) == 0) {
        const int n8 = n / 8;
        const dim3 grid8((unsigned) ((n8 + kThreads - 1) / kThreads), (unsigned) rows);
        launch_pdl(tap_hc4_v8_kernel<V4>, grid8, dim3(kThreads), 0, cs, (const V4*) R, n8, (uint4*) out, ld_out / 8);
    } else {
        const int n4 = n / 4;
        const dim3 grid((unsigned) ((n4 + kThreads - 1) / kThreads), (unsigned) rows);
        if (hc == 4)
            launch_pdl(tap_hc4_kernel<V4>, grid, dim3(kThreads), 0, cs, (const V4*) R, n4, (ushort4*) out, ld_out / 4);
        else
            launch_pdl(tap_kernel<V4>, grid, dim3(kThreads), 0, cs, (const V4*) R, hc, n4, (ushort4*) out, ld_out / 4);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "dflash2_tap launch: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void dflash2_tap(const float* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream) {
    launch<float4>(R, rows, hc, n, out, ld_out, stream);
}

void dflash2_tap(const uint16_t* R, int64_t rows, int hc, int n, uint16_t* out, int64_t ld_out, void* stream) {
    launch<ushort4>(R, rows, hc, n, out, ld_out, stream);
}

}  // namespace basalt::kernels

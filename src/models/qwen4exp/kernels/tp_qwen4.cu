// src/models/qwen4exp/kernels/tp_qwen4.cu - Qwen4-specific TP=2 kernels: int8 bit-plane head row gather and the
// DFlash 2 draft-head top-k push/merge (see basalt/models/qwen4exp/kernels/tp_allreduce.hpp).
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/kernels/tp_sync.cuh"

#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {
namespace {

using namespace tp_detail;

__global__ void __launch_bounds__(256)
tp_gather_i8_rows_kernel(const uint8_t* __restrict__ src_planes, const float* __restrict__ src_scales,
                         const int32_t* __restrict__ row_ids, int n_rows, int hidden_vec,
                         uint8_t* __restrict__ dst_planes, float* __restrict__ dst_scales) {
    const int r = (int) blockIdx.x;
    if (r >= n_rows) return;
    const int src_r = row_ids[r];
    if (threadIdx.x == 0) dst_scales[r] = src_r >= 0 ? src_scales[src_r] : 0.0f;
    const uint4* src = reinterpret_cast<const uint4*>(src_planes + (size_t) (src_r >= 0 ? src_r : 0) * ((size_t) hidden_vec << 4));
    uint4* dst = reinterpret_cast<uint4*>(dst_planes + (size_t) r * ((size_t) hidden_vec << 4));
    for (int i = (int) threadIdx.x; i < hidden_vec; i += 256) {
        const uint4 v = src_r >= 0 ? src[i] : make_uint4(0u, 0u, 0u, 0u);
        st_wt_v4_u32(dst + i, v);
    }
}

__device__ __forceinline__ int df2_row_of(int c, int block, int per) {
    return (c / per) * block + (block - per) + (c % per);
}

__global__ void __launch_bounds__(256)
tp_dflash2_push_lp_kernel(const float* __restrict__ local_lp, const int32_t* __restrict__ row_ids,
                          float* __restrict__ peer_lp, int columns, int block, int per, int stride, int top_k,
                          uint64_t* head_epoch, uint64_t* peer_head_sig) {
    const int tid = (int) threadIdx.x;
    const int total = columns * top_k;
    for (int i = tid; i < total; i += 256) {
        const int c = i / top_k;
        const int j = i - c * top_k;
        const int r = df2_row_of(c, block, per);
        const int off = r * stride + 2 + 2 * j;
        const int32_t local_id = __float_as_int(local_lp[off]);
        const float sc = local_lp[off + 1];
        const int32_t gid = local_id >= 0 ? row_ids[local_id] : -1;
        const uint64_t pair = (uint64_t) (uint32_t) gid | ((uint64_t) __float_as_uint(sc) << 32);
        st_wt_u64(reinterpret_cast<uint64_t*>(peer_lp + off), pair);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        st_release_sys_u64(peer_head_sig, ep);
    }
}

__global__ void __launch_bounds__(256)
tp_dflash2_merge_lp_kernel(float* __restrict__ lp, const float* __restrict__ r1_lp,
                           int columns, int block, int per, int stride, int top_k,
                           uint64_t* head_epoch, const uint64_t* head_sig,
                           const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const int tid = (int) threadIdx.x;
    bool ok = true;
    if (tid == 0) {
        const uint64_t ep = *head_epoch + 1;
        *head_epoch = ep;
        ok = spin_wait_sig(head_sig, ep, abort_flag, timeout_flag);
    }
    if (__syncthreads_or(!ok)) return;
    __shared__ uint64_t s_a[256][16];
    for (int c = tid; c < columns; c += 256) {
        const int r = df2_row_of(c, block, per);
        float* a = lp + (size_t) r * stride + 2;
        const uint64_t* b = reinterpret_cast<const uint64_t*>(r1_lp + (size_t) r * stride + 2);
        for (int j = 0; j < top_k; ++j) {
            const uint32_t id = (uint32_t) __float_as_int(a[2 * j]);
            const uint32_t sc = __float_as_uint(a[2 * j + 1]);
            s_a[tid][j] = (uint64_t) id | ((uint64_t) sc << 32);
        }
        int ia = 0, ib = 0;
        uint64_t pa = top_k > 0 ? s_a[tid][0] : 0ull;
        uint64_t pb = top_k > 0 ? ld_cg_u64(b) : 0ull;
        for (int j = 0; j < top_k; ++j) {
            const int32_t aid = (int32_t) (uint32_t) pa;
            const float asc = __uint_as_float((uint32_t) (pa >> 32));
            const int32_t bid = (int32_t) (uint32_t) pb;
            const float bsc = __uint_as_float((uint32_t) (pb >> 32));
            const bool va = ia < top_k && aid >= 0;
            const bool vb = ib < top_k && bid >= 0;
            if (!va && !vb) {
                a[2 * j] = __int_as_float(-1);
                a[2 * j + 1] = 0.0f;
                continue;
            }
            const bool take_a = !vb || (va && ((asc > bsc) || (asc == bsc && aid < bid)));
            if (take_a) {
                a[2 * j] = __int_as_float(aid);
                a[2 * j + 1] = asc;
                if (++ia < top_k) pa = s_a[tid][ia];
            } else {
                a[2 * j] = __int_as_float(bid);
                a[2 * j + 1] = bsc;
                if (++ib < top_k) pb = ld_cg_u64(b + ib);
            }
        }
    }
}

}  // namespace

void tp_gather_i8_rows(const uint8_t* src_planes, const float* src_scales, const int32_t* row_ids,
                       int n_rows, int hidden, uint8_t* dst_planes, float* dst_scales, void* stream) {
    if (n_rows <= 0 || hidden <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_gather_i8_rows_kernel<<<(unsigned) n_rows, 256, 0, cs>>>(
        src_planes, src_scales, row_ids, n_rows, hidden >> 4, dst_planes, dst_scales);
}

void tp_dflash2_push_lp(const float* local_lp, const int32_t* row_ids, float* peer_lp,
                        int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_dflash2_push_lp_kernel<<<1, 256, 0, cs>>>(
        local_lp, row_ids, peer_lp, columns, block, per, stride, top_k,
        sync.head_epoch, sync.peer_head_sig);
}

void tp_dflash2_merge_lp(float* lp, const float* r1_lp,
                         int columns, int block, int per, int stride, int top_k, const TpSync& sync, void* stream) {
    if (columns <= 0 || top_k <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    tp_dflash2_merge_lp_kernel<<<1, 256, 0, cs>>>(
        lp, r1_lp, columns, block, per, stride, top_k,
        sync.head_epoch, sync.head_sig, sync.d_abort, sync.d_timeout);
}

}  // namespace basalt::kernels

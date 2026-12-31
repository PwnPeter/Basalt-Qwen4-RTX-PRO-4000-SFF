// src/models/qwen4exp/kernels/resident_plan.cuh - one group's plan when every routed expert is resident, as one block
// of kResidentPlanMax threads (resident_plan in verify_kernels.hpp describes the layout); shared by resident_plan's own
// kernel and the router that plans its rows itself (native_router_plan).
#pragma once
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cstdint>

namespace basalt::kernels {

// a block of kResidentPlanMax threads plans up to kResidentPlanEntries entries (kVerifyMaxT tokens x top-8): one warp
// ranks the window's entries in order, so an expert's entries keep their order, and its groups follow the order of the
// experts' first entries (a scan over the entries places them)
inline constexpr int kResidentPlanMax = 1024;
inline constexpr int kResidentPlanExperts = 1024;   // one thread an expert
static_assert(kVerifyMaxT * 8 <= kResidentPlanEntries, "resident_plan: a window's entries at top-8");
static_assert(kResidentPlanEntries <= 2 * kResidentPlanMax, "resident_plan: two entries a thread in the scan");
static_assert(kResidentPlanExperts <= 1024, "resident_plan: an expert id in ten bits");

// `tid` is the thread's index in a block of kResidentPlanMax threads; every thread of the block calls it
__device__ __forceinline__ void resident_plan_block(int tid, const int32_t* __restrict__ ids, int n, int k,
                                                    const int32_t* __restrict__ res, int n_expert,
                                                    const uint8_t* cache_base, const unsigned long long* slot_off,
                                                    long long blob, int32_t* __restrict__ pl, long long capx,
                                                    uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err,
                                                    uint32_t* tally = nullptr) {
    __shared__ int32_t s_ids[kResidentPlanEntries];
    __shared__ uint16_t s_rank[kResidentPlanEntries];   // an entry's place among its expert's entries
    __shared__ int32_t s_cnt[kResidentPlanExperts];
    __shared__ int32_t s_first[kResidentPlanExperts];
    __shared__ int s_bad;
    if (tid == 0) s_bad = 0;
    for (int x = tid; x < kResidentPlanExperts; x += kResidentPlanMax) s_cnt[x] = 0;
    __syncthreads();
    for (int j = tid; j < n; j += kResidentPlanMax) {
        const int32_t eid = ids[j];
        s_ids[j] = eid;
        if (eid < 0 || eid >= n_expert || res[eid] < 0) atomicOr(&s_bad, 1);
        else if (tally != nullptr) atomicAdd(&tally[eid], 1u);   // the expert map's routed counts
    }
    __syncthreads();
    if (s_bad || n > kResidentPlanEntries || n_expert > kResidentPlanExperts) {
        if (tid == 0 && skip != nullptr) *skip = 0;
        if (tid == 0 && skip == nullptr) {   // no host plan to fall back on: an empty plan, and the host is told
            pl[0] = 0; pl[1] = 0; pl[2] = 0;
            if (plan_err != nullptr) { *plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    // each entry's place among its expert's entries, its expert's count and first entry: one warp walks the entries in
    // order, 32 at a time (the lanes of an expert ranked by lane after the expert's earlier entries)
    if (tid < 32) {
        for (int c = 0; c < n; c += 32) {
            const int j = c + tid;
            const int x = j < n ? s_ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, j < n);   // the lanes of x: ten ballots (match.any is slow)
#pragma unroll
            for (int bit = 0; bit < 10; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
                same &= (x >> bit) & 1 ? set : ~set;
            }
            if (j < n) {
                const int base = s_cnt[x], r = base + __popc(same & ((1u << tid) - 1u));
                s_rank[j] = (uint16_t) r;
                if (r == 0) s_first[x] = j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s_cnt[x] = base + __popc(same);
            }
            __syncwarp();
        }
    }
    __syncthreads();
    const int e = tid;
    const int cnt = e < n_expert ? s_cnt[e] : 0;

    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;

    // an expert's first group and first entry: the groups and entries of the experts whose first entry comes earlier,
    // an exclusive scan over the entries (an expert counted at its first entry), two entries a thread
    __shared__ int32_t s_wg[32], s_we[32];
    __shared__ int32_t s_grp[kResidentPlanExperts], s_ent[kResidentPlanExperts];
    __shared__ int s_groups;
    {
        const int lane = tid & 31, warp = tid >> 5;
        int wg[2] = {0, 0}, we[2] = {0, 0}, x[2] = {-1, -1};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = 2 * tid + i;
            if (j < n && s_first[s_ids[j]] == j) {
                x[i] = s_ids[j];
                wg[i] = (s_cnt[x[i]] + kGroupMaxEntries - 1) / kGroupMaxEntries;
                we[i] = s_cnt[x[i]];
            }
        }
        int ig = wg[0] + wg[1], ie = we[0] + we[1];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int vg = __shfl_up_sync(0xffffffffu, ig, o), ve = __shfl_up_sync(0xffffffffu, ie, o);
            if (lane >= o) { ig += vg; ie += ve; }
        }
        if (lane == 31) { s_wg[warp] = ig; s_we[warp] = ie; }
        __syncthreads();
        if (warp == 0) {
            int g = s_wg[lane], en = s_we[lane];
            const int g_in = g, e_in = en;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int vg = __shfl_up_sync(0xffffffffu, g, o), ve = __shfl_up_sync(0xffffffffu, en, o);
                if (lane >= o) { g += vg; en += ve; }
            }
            s_wg[lane] = g - g_in;   // the warps before: exclusive
            s_we[lane] = en - e_in;
            if (lane == 31) s_groups = g;
        }
        __syncthreads();
        int bg = s_wg[warp] + ig - (wg[0] + wg[1]), be = s_we[warp] + ie - (we[0] + we[1]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (x[i] >= 0) { s_grp[x[i]] = bg; s_ent[x[i]] = be; }
            bg += wg[i];
            be += we[i];
        }
        __syncthreads();
    }
    if (e < n_expert && cnt > 0) {
        const int grp_idx = s_grp[e], ent_start = s_ent[e];
        const int32_t slot = res[e];
        const unsigned long long p =
            (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        const int ng = (cnt + kGroupMaxEntries - 1) / kGroupMaxEntries;
        for (int q = 0; q < ng; ++q) {
            ptr[grp_idx + q] = p;
            start[grp_idx + q] = ent_start + q * kGroupMaxEntries;
        }
    }
    for (int j = tid; j < n; j += kResidentPlanMax) {
        const int at = s_ent[s_ids[j]] + s_rank[j];
        dst[at] = j;
        tok[at] = j / k;
    }
    if (tid == 0) {
        const int groups = s_groups;
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
        if (skip != nullptr) {
            __threadfence();
            *skip = ring;
        }
    }
}

// Where a router launch writes its plan: resident_plan's arrays in PlanArgs::plan, or the device-planned tail's DmPlan in
// PlanArgs::dm_plan. The tail's plan takes misses (an expert outside VRAM: kind -1 and no group); the other has none.
struct PlanOut {
    int32_t *counts, *start, *dst, *tok, *kind, *start2;
    unsigned long long* ptr;
    template <class PlanArgs>
    __device__ __forceinline__ static PlanOut of(const PlanArgs& p) {
        if (p.dm_plan != nullptr)
            return {p.dm_plan->counts, p.dm_plan->start, p.dm_plan->dst, p.dm_plan->tok, p.dm_plan->kind, nullptr, p.dm_plan->ptr};
        const long long capx = p.capx;
        int32_t* start = p.plan + 4;
        const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
        return {p.plan, start, start + capx + 1, start + capx + 1 + capx, nullptr, p.plan + ptr_off + 4 * capx,
                (unsigned long long*) (p.plan + ptr_off)};
    }
    template <class PlanArgs>
    __device__ __forceinline__ static unsigned long long slot_ptr(const PlanArgs& p, int32_t slot) {
        return (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
    }
    // one thread: `ne` of the window's n entries in `groups` groups
    __device__ __forceinline__ void finish(int groups, int ne, int n) const {
        start[groups] = ne;
        if (start2 != nullptr) start2[0] = ne;
        counts[0] = groups;
        counts[1] = ne;
        counts[2] = 0;
        if (kind != nullptr) counts[3] = n - ne;
    }
};

template <int NE_MAX>
struct Plan64Smem {
    int32_t ids[64];
    uint8_t cnt[NE_MAX];
    uint8_t first[NE_MAX];
    uint8_t rank[64];
    int32_t ent[NE_MAX];
    int32_t wg[2], we[2];
    unsigned bad_w[2];
};

// Two-warp plan (PlanOut) for n_tok <= kGroupMaxEntries and n_tok * KT <= 64 (every active expert has one group).
// Called only by threads tid in [0, 64) after all s.ids[0..n-1] and s.cnt[0..NE_MAX-1]==0 are visible.
template <int KT, int BITS, int NE_MAX, class PlanArgs>
__device__ __forceinline__ void plan_64(int tid, int n_tok, const PlanArgs& p, Plan64Smem<NE_MAX>& s) {
    const int n = n_tok * KT;
    const int x = tid < n ? s.ids[tid] : -1;
    const int32_t slot = tid < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x], 1u);
    const bool dm = p.dm_plan != nullptr, hit = slot >= 0;
    const unsigned bad_ballot = __ballot_sync(0xffffffffu, tid < n && !hit);
    if ((tid & 31) == 0) s.bad_w[tid >> 5] = bad_ballot;
    if (dm && tid < n) {
        p.dm_plan->kind[tid] = hit ? 0 : -1;
        if (!hit) s.ids[tid] = -1;
    }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    if (!dm && (s.bad_w[0] | s.bad_w[1]) != 0u) {
        if (tid == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    if (tid < 32) {
        for (int c = 0; c < n; c += 32) {
            const int j = c + tid;
            const int ex = j < n ? s.ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, ex >= 0);
#pragma unroll
            for (int bit = 0; bit < BITS; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (ex >> bit) & 1);
                same &= (ex >> bit) & 1 ? set : ~set;
            }
            if (ex >= 0) {
                const int base = (int) s.cnt[ex];
                const int r = base + __popc(same & ((1u << tid) - 1u));
                s.rank[j] = (uint8_t) r;
                if (r == 0) s.first[ex] = (uint8_t) j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s.cnt[ex] = (uint8_t) (base + __popc(same));
            }
            __syncwarp();
        }
    }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    const int lane = tid & 31, w = tid >> 5;
    const bool is_first = hit && (int) s.first[x] == tid;
    const int wg_mine = is_first ? 1 : 0;
    const int we_mine = is_first ? (int) s.cnt[x] : 0;
    int ig = wg_mine, ie = we_mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg = __shfl_up_sync(0xffffffffu, ig, o);
        const int ve = __shfl_up_sync(0xffffffffu, ie, o);
        if (lane >= o) { ig += vg; ie += ve; }
    }
    if (lane == 31) { s.wg[w] = ig; s.we[w] = ie; }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    const int base_g = (w == 1 ? s.wg[0] : 0) + ig - wg_mine;
    const int base_e = (w == 1 ? s.we[0] : 0) + ie - we_mine;
    const int groups = s.wg[0] + s.wg[1], ne = s.we[0] + s.we[1];
    const PlanOut o = PlanOut::of(p);
    if (is_first) {
        s.ent[x] = base_e;
        o.ptr[base_g] = PlanOut::slot_ptr(p, slot);
        o.start[base_g] = base_e;
    }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    if (hit) {
        const int at = s.ent[x] + (int) s.rank[tid];
        o.dst[at] = tid;
        o.tok[at] = tid / KT;
    }
    if (tid == 0) o.finish(groups, ne, n);
}

template <int NE_MAX>
struct Plan128Smem {
    int32_t ids[128];
    uint8_t cnt[NE_MAX];
    uint8_t first[NE_MAX];
    uint8_t rank[128];
    int32_t ent[NE_MAX];
    int32_t wg[4], we[4];
    unsigned bad_w[4];
};

// Four-warp plan (PlanOut) for n_tok * KT <= 128 (e.g. C2 batch windows T=9..16 at K=8). resident_plan's arrays split any
// expert with cnt > kGroupMaxEntries into ceil(cnt / kGroupMaxEntries) groups, bit-identical to resident_plan_block; the
// tail's plan keeps one group an expert (dm_group's: the tile kernels cut a longer group themselves).
// Called only by threads tid in [0, 128) after all s.ids[0..n-1] and s.cnt[0..NE_MAX-1]==0 are visible.
template <int KT, int BITS, int NE_MAX, class PlanArgs>
__device__ __forceinline__ void plan_128(int tid, int n_tok, const PlanArgs& p, Plan128Smem<NE_MAX>& s) {
    const int n = n_tok * KT;
    const int x = tid < n ? s.ids[tid] : -1;
    const int32_t slot = tid < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x], 1u);
    const bool dm = p.dm_plan != nullptr, hit = slot >= 0;
    const unsigned bad_ballot = __ballot_sync(0xffffffffu, tid < n && !hit);
    if ((tid & 31) == 0) s.bad_w[tid >> 5] = bad_ballot;
    if (dm && tid < n) {
        p.dm_plan->kind[tid] = hit ? 0 : -1;
        if (!hit) s.ids[tid] = -1;
    }
    asm volatile("barrier.sync 1, 128;" ::: "memory");
    if (!dm && (s.bad_w[0] | s.bad_w[1] | s.bad_w[2] | s.bad_w[3]) != 0u) {
        if (tid == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    if (tid < 32) {
        for (int c = 0; c < n; c += 32) {
            const int j = c + tid;
            const int ex = j < n ? s.ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, ex >= 0);
#pragma unroll
            for (int bit = 0; bit < BITS; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (ex >> bit) & 1);
                same &= (ex >> bit) & 1 ? set : ~set;
            }
            if (ex >= 0) {
                const int base = (int) s.cnt[ex];
                const int r = base + __popc(same & ((1u << tid) - 1u));
                s.rank[j] = (uint8_t) r;
                if (r == 0) s.first[ex] = (uint8_t) j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s.cnt[ex] = (uint8_t) (base + __popc(same));
            }
            __syncwarp();
        }
    }
    asm volatile("barrier.sync 1, 128;" ::: "memory");
    const int lane = tid & 31, w = tid >> 5;
    const bool is_first = hit && (int) s.first[x] == tid;
    const int cnt_mine = is_first ? (int) s.cnt[x] : 0;
    const int wg_mine = dm ? (int) is_first : (cnt_mine + kGroupMaxEntries - 1) / kGroupMaxEntries;
    const int we_mine = cnt_mine;
    int ig = wg_mine, ie = we_mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg = __shfl_up_sync(0xffffffffu, ig, o);
        const int ve = __shfl_up_sync(0xffffffffu, ie, o);
        if (lane >= o) { ig += vg; ie += ve; }
    }
    if (lane == 31) { s.wg[w] = ig; s.we[w] = ie; }
    asm volatile("barrier.sync 1, 128;" ::: "memory");
    int warp_g0 = 0, warp_e0 = 0;
#pragma unroll
    for (int pw = 0; pw < 4; ++pw) {
        if (pw < w) { warp_g0 += s.wg[pw]; warp_e0 += s.we[pw]; }
    }
    const int base_g = warp_g0 + ig - wg_mine;
    const int base_e = warp_e0 + ie - we_mine;
    const int groups = s.wg[0] + s.wg[1] + s.wg[2] + s.wg[3], ne = s.we[0] + s.we[1] + s.we[2] + s.we[3];
    const PlanOut o = PlanOut::of(p);
    if (is_first) {
        s.ent[x] = base_e;
        const unsigned long long addr = PlanOut::slot_ptr(p, slot);
        for (int q = 0; q < wg_mine; ++q) {
            o.ptr[base_g + q] = addr;
            o.start[base_g + q] = base_e + q * kGroupMaxEntries;
        }
    }
    asm volatile("barrier.sync 1, 128;" ::: "memory");
    if (hit) {
        const int at = s.ent[x] + (int) s.rank[tid];
        o.dst[at] = tid;
        o.tok[at] = tid / KT;
    }
    if (tid == 0) o.finish(groups, ne, n);
}

}  // namespace basalt::kernels

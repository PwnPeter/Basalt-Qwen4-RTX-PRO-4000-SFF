// tests/models/qwen4exp/kernels/ple_win_parity.cpp - native_ple_window against the verify window's per-row chain (native_gr_post,
// ple_block_projected, ple_history_advance, the history copy), bitwise, for windows of 1..7 rows; then both forms
// captured as graphs and timed at T = 1..4.
//   ple_win_parity [iters]
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_postops.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
// a pageable copy may return before it lands and the non-blocking test stream does not wait for it: finish it here
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "up");
    ck(cudaDeviceSynchronize(), "up sync");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
}  // namespace

int main(int argc, char** argv) {
    const int iters = argc > 1 ? std::atoi(argv[1]) : 500;
    constexpr int N = k::NG_N_EMBD, H = k::NG_HC, D = k::NG_HC_DIM, HS = k::NG_HIST * k::NG_HC_DIM, MT = 8;
    std::mt19937 rng(23);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto randv = [&](size_t n, float sc, float off) { std::vector<float> v(n); for (auto& x : v) x = off + sc * nd(rng); return v; };
    std::vector<uint16_t> conv(4 * (size_t) D);
    for (auto& w : conv) w = __half_as_ushort(__float2half(0.3f * nd(rng)));
    const auto h_R = randv((size_t) MT * D, 1.0f, 0.0f), h_bo = randv((size_t) MT * N, 0.5f, 0.0f),
               h_inj = randv((size_t) MT * H, 2.0f, 0.0f), h_key = randv((size_t) MT * D, 0.2f, 0.0f),
               h_val = randv((size_t) MT * N, 0.5f, 0.0f), h_hist = randv((size_t) HS, 1.0f, 0.0f),
               h_nk = randv(D, 0.1f, 1.0f), h_nq = randv(D, 0.1f, 1.0f), h_nc = randv(D, 0.1f, 1.0f);
    float *R = dalloc<float>((size_t) MT * D), *bo = dalloc<float>((size_t) MT * N), *inj = dalloc<float>((size_t) MT * H),
          *key = dalloc<float>((size_t) MT * D), *val = dalloc<float>((size_t) MT * N), *hist = dalloc<float>(HS),
          *snap = dalloc<float>((size_t) MT * HS), *nk = dalloc<float>(D), *nq = dalloc<float>(D), *nc = dalloc<float>(D),
          *win = dalloc<float>(2 * (size_t) MT * D);
    uint16_t* cw = dalloc<uint16_t>(4 * (size_t) D);
    up(bo, h_bo); up(inj, h_inj); up(key, h_key); up(val, h_val); up(nk, h_nk); up(nq, h_nq); up(nc, h_nc); up(cw, conv);
    void* scratch = nullptr;
    ck(cudaMalloc(&scratch, k::ple_block_scratch_bytes() + (size_t) D * 4 + 256), "scratch");
    float* normalized = (float*) ((uint8_t*) scratch + k::ple_block_scratch_bytes());
    k::PleWeights w;
    w.norm_key = nk; w.norm_query = nq; w.norm_conv = nc; w.conv1d_f16 = cw;
    cudaStream_t st;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    auto reference = [&](int T, int fork = 0) {   // the verify window's per-row chain
        for (int t = 0; t < T; ++t) {
            if (fork && t == T - 1)
                ck(cudaMemcpyAsync(hist, snap + (size_t) (fork - 1) * HS, HS * sizeof(float),
                                   cudaMemcpyDeviceToDevice, st), "common history");
            float* Rt = R + (size_t) t * D;
            k::native_gr_post(Rt, bo + (size_t) t * N, inj + (size_t) t * H, Rt, N, H, st);
            k::PleOut po;
            po.normalized = normalized;
            po.result = Rt;
            k::ple_block_projected(key + (size_t) t * D, val + (size_t) t * N, Rt, hist, w, po, scratch, st);
            k::ple_history_advance(hist, normalized, st);
            ck(cudaMemcpyAsync(snap + (size_t) t * HS, hist, (size_t) HS * 4, cudaMemcpyDeviceToDevice, st), "snap");
        }
    };
    auto fused = [&](int T, const int32_t* depth = nullptr) {
        k::PleWindowArgs a;
        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hist; a.hist_snap = snap;
        a.scratch = win; a.T = T; a.last_depth = depth;
        k::native_ple_window(a, w, st);
    };
    auto reset = [&] {
        ck(cudaDeviceSynchronize(), "sync");
        up(R, h_R); up(hist, h_hist);
        ck(cudaMemsetAsync(snap, 0, (size_t) MT * HS * 4, st), "memset");
        ck(cudaStreamSynchronize(st), "sync");
    };
    int fail = 0;
    // Batched prompt residuals against the explicitly widened, per-row FP32 reference. Reuse
    // the larger allocations for A3B, interpreting all offsets at that model's actual stride.
    namespace model = basalt::models::qwen4exp;
    uint16_t* packed = dalloc<uint16_t>((size_t) MT * D);
    float* gates = dalloc<float>((size_t) MT * H);
    std::vector<uint16_t> encoded(h_R.size());
    std::vector<float> wide(h_R.size());
    for (size_t i = 0; i < h_R.size(); ++i) {
        encoded[i] = k::bf16_from_f32(h_R[i]);
        wide[i] = k::f32_from_bf16(encoded[i]);
    }
    for (int shape : {model::kA3bShape, model::kFlashShape}) {
        model::active_shape_index_ref() = shape;
        const int n = k::ple_n_embd(), d = n * H;
        for (int T : {1, 3, 8}) {
            up(R, wide); up(hist, h_hist);
            for (int t = 0; t < T; ++t) {
                k::PleOut po;
                po.normalized = normalized;
                po.result = R + t * d;
                k::ple_block_projected(key + t * d, val + t * n, R + t * d, hist, w, po, scratch, st);
                k::ple_history_advance(hist, normalized, st);
            }
            ck(cudaStreamSynchronize(st), "prompt reference");
            const auto ref = down(R, (size_t) T * d), ref_hist = down(hist, (size_t) k::NG_HIST * d);
            up(packed, encoded); up(hist, h_hist);
            k::native_ple_postops_batch(key, packed, val, hist, w, win, gates, T, st);
            ck(cudaStreamSynchronize(st), "batch prompt");
            const auto result = down(packed, ref.size());
            size_t diff = ndiff(ref_hist, down(hist, ref_hist.size()));
            for (size_t i = 0; i < ref.size(); ++i) diff += result[i] != k::bf16_from_f32(ref[i]);
            std::printf("BF16 prompt N=%d T=%d differing residual/history values %zu\n", n, T, diff);
            fail += diff != 0;
        }
    }
    ck(cudaFree(packed), "free prompt");
    ck(cudaFree(gates), "free gates");
    for (int T = 1; T <= MT; ++T) {
        std::vector<float> out[2][3];
        for (int v = 0; v < 2; ++v) {
            reset();
            if (v == 0) reference(T); else fused(T);
            ck(cudaStreamSynchronize(st), "sync");
            out[v][0] = down(R, (size_t) T * D);
            out[v][1] = down(hist, HS);
            out[v][2] = down(snap, (size_t) T * HS);
        }
        const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
        std::printf("T=%d  result %zu  history %zu  snapshots %zu  differing values%s\n", T, d0, d1, d2,
                    d0 + d1 + d2 ? "  DIFF" : "");
        fail += d0 + d1 + d2 != 0;
        for (int j = 0; j < 3 && T == 2; ++j)
            for (size_t i = 0; i < out[0][j].size(); ++i)
                if (std::memcmp(&out[0][j][i], &out[1][j][i], 4) != 0) {
                    std::printf("   first diff of %d at %zu: %.9g vs %.9g\n", j, i, out[0][j][i], out[1][j][i]);
                    break;
                }
    }
    // Replay the primary chain up to the sibling's parent for each possible split.
    int32_t* depth = dalloc<int32_t>(1);
    for (int T = 3; T <= MT; ++T) {
        for (int d = 1; d < T - 1; ++d) {
            reset();
            reference(T, d);
            ck(cudaStreamSynchronize(st), "split reference");
            const auto expected = down(R, (size_t) T * D), snapshots = down(snap, (size_t) T * HS);
            reset();
            up(depth, std::vector<int32_t>{d});
            fused(T, depth);
            ck(cudaStreamSynchronize(st), "split");
            if (ndiff(expected, down(R, (size_t) T * D)) || ndiff(snapshots, down(snap, (size_t) T * HS))) {
                std::printf("split T=%d d=%d DIFF\n", T, d);
                ++fail;
            }
        }
    }
    ck(cudaFree(depth), "depth");
    // segments of different sequences (a batch window): each segment over its own history equals the window of that
    // segment alone; every split of T rows, one-row segments included
    {
        const auto h_hists = randv((size_t) MT * HS, 1.0f, 0.0f);
        float* hists = dalloc<float>((size_t) MT * HS);
        float* hsnap = dalloc<float>((size_t) MT * HS);
        float** slots = dalloc<float*>(MT);
        std::vector<float*> ptrs(MT);
        for (int i = 0; i < MT; ++i) ptrs[i] = hists + (size_t) i * HS;
        up(slots, ptrs);
        k::SegRow* dseg = dalloc<k::SegRow>(MT);
        for (int T = 1; T <= MT; ++T) {
            for (int trial = 0; trial < 12; ++trial) {
                std::vector<int> lens;
                for (int left = T; left > 0;) {
                    const int n = trial == 0 ? 1 : 1 + (int) (rng() % (unsigned) left);
                    lens.push_back(n);
                    left -= n;
                }
                std::vector<k::SegRow> tab((size_t) T);
                for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                    for (int j = 0; j < lens[s2]; ++j) {
                        k::SegRow& e = tab[r0 + (size_t) j];
                        std::memset(&e, 0, sizeof e);
                        e.slot = e.row0 = (int32_t) r0; e.j = j; e.n = lens[s2]; e.n_keep = lens[s2];
                    }
                std::vector<float> out[2][3];
                for (int v = 0; v < 2; ++v) {
                    ck(cudaDeviceSynchronize(), "sync");
                    up(R, h_R); up(hists, h_hists); up(dseg, tab);
                    ck(cudaMemsetAsync(hsnap, 0, (size_t) MT * HS * 4, st), "memset");
                    ck(cudaStreamSynchronize(st), "sync");
                    if (v == 0) {
                        for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2) {
                            k::PleWindowArgs a;
                            a.R = R + r0 * D; a.block_out = bo + r0 * N; a.inject = inj + r0 * H;
                            a.key = key + r0 * D; a.value = val + r0 * N; a.history = hists + r0 * HS;
                            a.hist_snap = hsnap + r0 * HS; a.scratch = win; a.T = lens[s2];
                            k::native_ple_window(a, w, st);
                        }
                    } else {
                        k::PleWindowArgs a;
                        a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hists;
                        a.hist_snap = hsnap; a.scratch = win; a.T = T; a.segs = dseg; a.slot_history = slots;
                        k::native_ple_window(a, w, st);
                        ck(cudaStreamSynchronize(st), "verify");
                        if (down(hists, h_hists.size()) != h_hists) ++fail;
                        // Reconstruct every possible accepted prefix from the same verifier output.
                        for (int kept = 1; kept <= T; ++kept) {
                            up(hists, h_hists);
                            for (auto& e : tab) e.n_keep = std::min(e.n, kept);
                            up(dseg, tab);
                            k::ple_hist_commit(slots, win + (size_t) T * D, dseg, D, T, st);
                            for (int t = 0; t < T; ++t)
                                if (tab[t].j + 1 == kept)
                                    ck(cudaMemcpyAsync(hsnap + (size_t) t * HS, ptrs[tab[t].slot], (size_t) HS * 4,
                                                       cudaMemcpyDeviceToDevice, st), "prefix");
                            ck(cudaStreamSynchronize(st), "commit");
                        }
                    }
                    ck(cudaStreamSynchronize(st), "sync");
                    out[v][0] = down(R, (size_t) T * D);
                    // the histories held at each segment's first row
                    std::vector<float> hh = down(hists, (size_t) T * HS), sn = down(hsnap, (size_t) T * HS), keep;
                    for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
                        keep.insert(keep.end(), hh.begin() + (long) (r0 * HS), hh.begin() + (long) ((r0 + 1) * HS));
                    out[v][1] = keep;
                    out[v][2] = sn;
                }
                const size_t d0 = ndiff(out[0][0], out[1][0]), d1 = ndiff(out[0][1], out[1][1]), d2 = ndiff(out[0][2], out[1][2]);
                if (d0 + d1 + d2 != 0 || trial == 0 || trial == 11) {
                    std::printf("segments T=%d [", T);
                    for (int n : lens) std::printf(" %d", n);
                    std::printf(" ]  result %zu  history %zu  snapshots %zu  differing values%s\n", d0, d1, d2,
                                d0 + d1 + d2 ? "  DIFF" : "");
                }
                fail += d0 + d1 + d2 != 0;
            }
        }
    }
    // microbench: each form captured once per T, replayed
    for (int T = 1; T <= 4; ++T) {
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            reset();
            cudaGraph_t g;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            if (v == 0) reference(T); else fused(T);
            ck(cudaStreamEndCapture(st, &g), "end capture");
            ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
            for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "bench");
            cudaEventElapsedTime(&ms[v], e0, e1);
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        }
        std::printf("bench: T=%d  per-row chain %.2f us  window %.2f us\n", T, 1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
    }
    // microbench: an 8-row window split into segments, one segment-table call vs one call per segment
    for (const std::vector<int>& lens : std::vector<std::vector<int>>{{1, 1, 1, 1, 1, 1, 1, 1}, {2, 2, 2, 2}, {4, 4}, {8}}) {
        const int T = 8;
        std::vector<k::SegRow> tab((size_t) T);
        for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2)
            for (int j = 0; j < lens[s2]; ++j) {
                k::SegRow& e = tab[r0 + (size_t) j];
                std::memset(&e, 0, sizeof e);
                e.slot = e.row0 = (int32_t) r0; e.j = j; e.n = lens[s2]; e.n_keep = lens[s2];
            }
        k::SegRow* dseg = dalloc<k::SegRow>(T);
        up(dseg, tab);
        float* hists = dalloc<float>((size_t) T * HS);
        float* hsnap = dalloc<float>((size_t) T * HS);
        float** slots = dalloc<float*>(T);
        std::vector<float*> ptrs(T);
        for (int i = 0; i < T; ++i) ptrs[i] = hists + (size_t) i * HS;
        up(slots, ptrs);
        float ms[2];
        for (int v = 0; v < 2; ++v) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "capture");
            if (v == 0) {
                for (size_t s2 = 0, r0 = 0; s2 < lens.size(); r0 += (size_t) lens[s2], ++s2) {
                    k::PleWindowArgs a;
                    a.R = R + r0 * D; a.block_out = bo + r0 * N; a.inject = inj + r0 * H; a.key = key + r0 * D;
                    a.value = val + r0 * N; a.history = hists + r0 * HS; a.hist_snap = hsnap + r0 * HS; a.scratch = win;
                    a.T = lens[s2];
                    k::native_ple_window(a, w, st);
                }
            } else {
                k::PleWindowArgs a;
                a.R = R; a.block_out = bo; a.inject = inj; a.key = key; a.value = val; a.history = hists;
                a.hist_snap = hsnap; a.scratch = win; a.T = T; a.segs = dseg; a.slot_history = slots;
                k::native_ple_window(a, w, st);
                k::ple_hist_commit(slots, win + (size_t) T * D, dseg, D, T, st);
            }
            ck(cudaStreamEndCapture(st, &g), "end capture");
            ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
            for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, st);
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0, st);
            for (int i = 0; i < iters; ++i) cudaGraphLaunch(ge, st);
            cudaEventRecord(e1, st);
            ck(cudaEventSynchronize(e1), "bench");
            cudaEventElapsedTime(&ms[v], e0, e1);
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
        }
        std::printf("bench: 8 rows in %zu segments  per-segment calls %.2f us  one segment-table call %.2f us\n",
                    lens.size(), 1000.0f * ms[0] / iters, 1000.0f * ms[1] / iters);
    }
    std::printf("%s\n", fail ? "PLE WINDOW PARITY FAILED" : "PLE WINDOW PARITY OK (bitwise)");
    return fail ? 1 : 0;
}

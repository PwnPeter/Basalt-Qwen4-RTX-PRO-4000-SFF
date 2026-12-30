// src/models/qwen4exp/decode/expert_dispatch.cpp - the pool's side of a layer: which routed experts go where.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"
#include "decode_ssd_stager.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/core/pinned.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

// ================================ THE ADAPTER ================================

void expert_pool_dispatch(void* user, const float*, const int32_t*, const float*, int64_t n_embd, int64_t, float*) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;   // a previous layer already failed; do not make it worse

    using namespace basalt::kernels::cpu;
    // Clause 3: the blob's internal offsets are compile-time constants, so a mismatched geometry does not
    // produce a wrong answer - it produces a walk off the end of the blob into the next expert's bytes, which
    // is finite and plausible.  Refuse, name the number, and let the driver report it.
    if (n_embd != H) {
        d.failed = true;
        d.fail = "the expert kernel is compiled for a 2560-wide activation";
        d.fail_layer = d.layers;
        return;
    }
    // a native pack runs its experts in verify windows only (the driver guarantees it)
    d.failed = true;
    d.fail = "the single-token expert path does not take a native (IQ) pack";
    d.fail_layer = d.layers;
}

namespace {
// the verify window's per-entry tables in `expert_pool_dispatch_multi` (`kind`, `Routes`)
// are fixed arrays of this many entries: every row of the widest window the verifier holds (kVerifyMaxT) with the model's
// 10 routed experts must fit, since a window planned for the zero-doorbell graph runs on this dispatch whenever an
// expert leaves VRAM before it runs.  A larger k is refused at run time rather than written past them.
constexpr int64_t kMaxWindowRows = basalt::kernels::kVerifyMaxT;
constexpr int64_t kMaxWindowEntries = kMaxWindowRows * 10;
// entries of one group the grouped GPU kernels take (s2_expert_grouped.cu's GMAX)
constexpr int kGroupMaxEntries = 8;
static_assert(kMaxWindowEntries <= INT16_MAX);

// A stable list per routed expert. Borrow the empty expert -> CPU job map until the plan is published.
// The first occurrence orders groups, and each chain visits the token rows in their original order.
struct Routes {
    int count = 0;
    int16_t first[kMaxWindowEntries], next[kMaxWindowEntries], rows[kMaxWindowEntries];

    void build(ExpertDispatch& d, const int32_t* ids, int n, bool allow_advise) {
        if (n <= 0 || n > kMaxWindowEntries) return;
        int16_t tail[kMaxWindowEntries];
        for (int i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            const bool valid = e >= 0 && e < d.n_expert;
            int q = valid ? d.job_of[(size_t) e] : -1;
            if (q < 0) {
                q = count++;
                if (valid) d.job_of[(size_t) e] = (int16_t) q;
                first[q] = (int16_t) i;
                rows[q] = 0;
            } else {
                next[tail[q]] = (int16_t) i;
            }
            next[i] = -1;
            tail[q] = (int16_t) i;
            ++rows[q];
        }
        int32_t want[128];
        int m = 0;
        for (int q = 0; q < count; ++q) {
            const int32_t e = ids[first[q]];
            if (e < 0 || e >= d.n_expert) continue;
            d.job_of[(size_t) e] = -1;
            if (!allow_advise || m == 128 || (d.host_res && d.host_res[d.layers * d.n_expert + e] >= 0) ||
                (d.peer && d.peer->has(d.layers, e))) continue;
            int fd;
            uint64_t off;
            if (d.src->file_extent(d.layers, e, fd, off)) want[m++] = e;
        }
        if (m) d.src->advise_cpu(d.layers, want, m);
    }
};
}  // namespace

void expert_pool_dispatch_multi(ExpertDispatch& d, const float* x_f, const int32_t* ids, int64_t n_tok, int64_t k,
                                float* out) {
    using namespace basalt::kernels::cpu;
    if (d.failed) return;
    if (n_tok < 1 || n_tok > kMaxWindowRows) {
        d.failed = true;
        d.fail = "a verify window has more tokens than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    if (k < 1 || n_tok * k > kMaxWindowEntries) {
        d.failed = true;
        d.fail = "a verify window routes more entries than the expert pool's window tables hold";
        d.fail_layer = d.layers;
        return;
    }
    const int64_t n = n_tok * k;
    // The expert -> job map is reset on every exit, not only the normal one: an early return after jobs were
    // assigned would otherwise leave stale indices for the next window's entries to reuse.
    struct JobOfReset {
        ExpertDispatch& d;
        const int32_t* ids;
        int64_t n;
        ~JobOfReset() {
            for (int64_t i = 0; i < n; ++i) {
                const int64_t e = ids[i];
                if (e >= 0 && e < d.n_expert) d.job_of[(size_t) e] = -1;
            }
        }
    } job_of_reset{d, ids, n};
    const int expert_place = models::qwen4exp::adapter_place(d.layers, models::qwen4exp::Proj::ExpertDown);
    if ((int64_t) d.act_multi.size() < n_tok) d.act_multi.resize((size_t) std::max<int64_t>(n_tok, MAXT));
    const ExpertLayout& lay = expert_layout();
    const bool native = lay.native;
    const size_t act_stride = native ? native_act_stride() : 0;   // an EXL3 layer's activation is its floats
    const int64_t H = (int64_t) lay.fmt[(size_t) d.layers].n_embd;   // the model's width: x_f's and out's row stride
    if (native && d.nact_multi.size() < (size_t) std::max<int64_t>(n_tok, MAXT) * act_stride)
        d.nact_multi.resize((size_t) std::max<int64_t>(n_tok, MAXT) * act_stride);
    if (d.job_of.size() != (size_t) d.n_expert) d.job_of.assign((size_t) d.n_expert, (int16_t) -1);
    if (d.jobs_multi.size() < (size_t) (n_tok * k)) d.jobs_multi.resize((size_t) (n_tok * k));
    if ((int64_t) d.fetch_groups.size() <= d.layers) d.fetch_groups.resize((size_t) d.layers + 1, 0);
    d.fetch_groups[(size_t) d.layers] = 0;
    const auto c0 = std::chrono::steady_clock::now();
    if (!d.usage.empty())
        for (int64_t i = 0; i < n_tok * k; ++i)
            if (ids[i] >= 0 && ids[i] < d.n_expert)
                d.usage[(size_t) d.layers * (size_t) d.n_expert + (size_t) ids[i]] += d.usage_weight;
    // ---- the GPU's share, decided and published FIRST so the GPU starts while the CPU works.  Distinct experts in
    // routing order; resident ones and the last pcie_num/256 of the missed ones go to the GPU.
    const bool ext = d.plan != nullptr && d.plan->ext_kind != nullptr;
    const bool host_plan = d.plan != nullptr && !ext && n <= d.plan->cap;
    const bool allow_advise =
        d.src != nullptr && basalt::platform::ram_reserve() <= basalt::platform::kDefaultRamReserveBytes;
    // Device-planned windows need no host grouping when file read-ahead is suppressed.
    Routes routes;
    if (host_plan || allow_advise) routes.build(d, ids, (int) n, allow_advise);
    int32_t kind[kMaxWindowEntries];       // per entry: -1 CPU, 0 VRAM, 1 PCIe
    if (ext) {
        for (int64_t i = 0; i < n; ++i) kind[i] = d.plan->ext_kind[i];
    } else if (host_plan) {
        const int nd = routes.count;
        const bool pcie_ok = d.pcie_num > 0 && d.src->pcie_layer(d.layers) && !expert_layout().has_per_expert(d.layers);
        int groups = 0, entries = 0, fetches = 0;
        GpuPlanSink& P = *d.plan;
        struct Fetch { int i0; };
        Fetch pcie_q[64];
        // ---- the bus's share (core::ExpertTier::bus_by_rows): the experts with the most rows go over the bus, the pool keeps the thin ones
        uint8_t to_bus[kMaxWindowEntries] = {};
        if (pcie_ok) {
            int mq[kMaxWindowEntries], mrows[kMaxWindowEntries], nm = 0;
            uint8_t mcopy[kMaxWindowEntries];
            for (int q = 0; q < nd; ++q) {
                const int i0 = routes.first[q];
                const int32_t e = ids[i0];
                if (e < 0 || e >= d.n_expert || (d.host_res != nullptr && d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ||
                    (d.peer != nullptr && d.peer->has(d.layers, e)))
                    continue;
                mq[nm] = q;
                mrows[nm] = routes.rows[q];
                mcopy[nm] = d.src->pinned(d.layers, e) && d.src->blob(d.layers, e) != nullptr;
                ++nm;
            }
            const double bus_us = (double) expert_layout().blob_bytes(d.layers) / ((d.bus_gbps > 0 ? d.bus_gbps : 25.0) * 1e3);
            uint8_t sel[kMaxWindowEntries];
            ExpertTier::bus_by_rows(mrows, mcopy, nm, d.cpu_us_expert, bus_us, d.pcie_num >= 256, kGroupMaxEntries,
                                    (int) std::min<int64_t>(P.staging_cap, 64), sel);
            for (int j = 0; j < nm; ++j) to_bus[mq[j]] = sel[j];
        }
        for (int q = 0; q < nd; ++q) {
            const int i0 = routes.first[q];
            const int32_t e = ids[i0];
            int kd = -1;
            unsigned long long ptr = 0;
            if (e >= 0 && e < d.n_expert) {
                const int32_t slot = d.host_res != nullptr ? d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] : -1;
                if (slot >= 0) {
                    kd = 0;
                    ptr = (unsigned long long) (d.cache_base + (d.cache_slot_off ? (size_t) d.cache_slot_off[slot]
                                                                                 : (size_t) slot * (size_t) d.cache_blob));
                } else if (d.peer != nullptr && d.peer->has(d.layers, e)) {
                    kd = 2;                        // multi-GPU: the second GPU computes it
                } else if (to_bus[q]) {
                    kd = 1;
                    int j = 0;
                    for (int i = i0; i >= 0; i = routes.next[i], ++j)
                        if (j % kGroupMaxEntries == 0) pcie_q[fetches++] = Fetch{i};
                    ++d.pcie_experts;
                }
            }
            for (int i = i0; i >= 0; i = routes.next[i]) kind[i] = kd;
            if (kd != 0) continue;                 // the VRAM groups first; the PCIe groups below
            // a group of more entries than the grouped kernels keep (kGroupMaxEntries) is several groups of one blob
            P.ptr[groups] = ptr;
            P.start[groups] = entries;
            int in_group = 0;
            for (int i = i0; i >= 0; i = routes.next[i]) {
                if (in_group == kGroupMaxEntries) {
                    ++groups;
                    P.ptr[groups] = ptr;
                    P.start[groups] = entries;
                    in_group = 0;
                }
                P.dst[entries] = i;
                P.tok[entries] = (int32_t) (i / k);
                ++entries;
                ++in_group;
            }
            ++groups;
        }
        P.start[groups] = entries;
        for (int q = 0; q < fetches; ++q) {       // the PCIe groups: the arena alias, entries after the VRAM ones
            const int i0 = pcie_q[q].i0;
            P.ptr2[q] = (unsigned long long) d.src->device_alias(d.layers, ids[i0]);
            P.start2[q] = entries;
            int seen = 0;
            for (int i = i0; i >= 0 && seen < kGroupMaxEntries; i = routes.next[i], ++seen) {
                P.dst[entries] = i;
                P.tok[entries] = (int32_t) (i / k);
                ++entries;
            }
        }
        P.start2[fetches] = entries;
        P.counts[0] = groups;
        P.counts[1] = entries;
        P.counts[2] = fetches;
        d.fetch_groups[(size_t) d.layers] = fetches;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (P.publish) P.publish(P.ctx);
        if (P.staged) P.staged(P.ctx);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            const int32_t e = ids[i];
            kind[i] = (e >= 0 && e < d.n_expert && d.host_res != nullptr &&
                       d.host_res[(size_t) d.layers * (size_t) d.n_expert + (size_t) e] >= 0) ? 0
                    : (e >= 0 && e < d.n_expert && d.peer != nullptr && d.peer->has(d.layers, e)) ? 2 : -1;
        }
    }
    const bool peer_ok = d.peer != nullptr && n <= basalt::core::PeerExperts::capacity();
    if (d.peer != nullptr && !ext && !peer_ok)   // a wide window: the peer's entries run on the CPU, from the host's blob
        for (int64_t i = 0; i < n; ++i)
            if (kind[i] == 2) kind[i] = -1;
    if (peer_ok && !ext) {         // multi-GPU: start the second GPU's share before the CPU's own work
        std::string perr;
        d.peer->adapt(d.row_adapter == nullptr ? PeerExperts::RowAdapters{}
                                               : PeerExperts::RowAdapters{d.adapters->slots(expert_place, d.peer->device()), d.adapters->stride(), d.row_adapter});
        if (!d.peer->launch(d.layers, x_f, ids, n_tok, k, kind, perr, out)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts could not be launched";
            d.fail_layer = d.layers;
            return;
        }
    }
    // the GPU's copy_rows_from_mapped zeroes the rows it computed itself
    const bool gpu_zeroes_hits = (d.plan != nullptr && n <= kMaxWindowEntries && n <= d.plan->cap);
    bool any_cpu = false;
    for (int64_t i = 0; i < n; ++i)
        if (kind[i] < 0) { any_cpu = true; break; }
    const auto c1 = std::chrono::steady_clock::now();
    if (any_cpu) {
        // a token whose experts all run on a GPU (CUDA0 or the peer) needs no CPU activation
        for (int64_t t = 0; t < n_tok; ++t) {
            bool cpu = false;   // an id of -1 (dropped by the route tail skip) needs no activation
            for (int64_t j = t * k; j < (t + 1) * k; ++j) cpu |= kind[j] < 0 && ids[j] >= 0;
            if (!cpu) continue;
            if (native && basalt::kernels::cpu::q2_native_kernels(lay.fmt[(size_t) d.layers].gu_type))   // a native Q2_0 pack: the Q2_0 kernels' activations
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
            else if (native)
                native_quant_act(lay.fmt[(size_t) d.layers], x_f + (size_t) t * H, d.nact_multi.data() + (size_t) t * act_stride);
            else
                act_quant_any(x_f + (size_t) t * H, H, d.act_multi[(size_t) t]);
        }
    }
    const auto c2 = std::chrono::steady_clock::now();
    int njobs = 0;
    int32_t job_expert[kMaxWindowEntries];
    uint8_t job_is_file[kMaxWindowEntries];
    int job_fd[kMaxWindowEntries];
    uint64_t job_off[kMaxWindowEntries];
    bool any_file_miss = false;
    const bool per_exp = native && lay.has_per_expert(d.layers);
    std::vector<NativeFmt> per_fmts;
    if (per_exp) per_fmts.reserve((size_t) n);
    for (int64_t t = 0; t < n_tok; ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int64_t i = t * k + j;
            const int64_t e = ids[i];
            float* row = out + (size_t) i * H;
            if (e < 0 && ext) {             // dropped by the route tail skip: no work, no contribution
                std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            if (e < 0 || e >= d.n_expert) {
                d.failed = true;
                d.fail = "a routed expert id is out of range";
                d.fail_layer = d.layers;
                d.fail_expert = e;
                return;
            }
            d.map.note((int) d.layers, (int) e);
            if (kind[i] >= 0) {             // CUDA0, PCIe, or a peer result staged into this row below
                if (kind[i] == 0) ++d.cache_hits;
                else ++d.offload_entries;   // PCIe or another GPU
                if (kind[i] == 2 && d.peer != nullptr) ++d.peer_entries;
                // multi-GPU: a direct peer launch is writing this row right now - zeroing it would race it;
                // dec_batch: copy_rows_from_mapped_kernel already zeroes kind 0/1 rows on the GPU;
                // ext: the GPU reads only the CPU rows
                if (!(ext || (kind[i] == 2 && d.peer != nullptr && d.peer->launched_direct()) ||
                      (gpu_zeroes_hits && (kind[i] == 0 || kind[i] == 1))))
                    std::memset(row, 0, (size_t) H * sizeof(float));
                continue;
            }
            ++d.cache_refused;
            int16_t& jo = d.job_of[(size_t) e];
            if (jo >= 0 && d.jobs_multi[(size_t) jo].nt == MAXT) jo = -1;   // a full job: the next entries of the expert start another
            if (jo < 0) {
                const uint8_t* b = d.src->blob(d.layers, e);
                if (b == nullptr) {
                    d.failed = true;
                    d.fail = "the expert source could not produce a blob";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    ++d.missing;
                    return;
                }
                jo = (int16_t) njobs++;
                ExpertJobMulti& nj = d.jobs_multi[(size_t) jo];
                nj.blob = b;
                nj.nt = 0;
                job_expert[(size_t) jo] = (int32_t) e;
                int efd = -1;
                uint64_t eoff = 0;
                const bool is_file = !d.src->pinned(d.layers, e) && d.src->file_extent(d.layers, e, efd, eoff);
                job_is_file[(size_t) jo] = is_file ? 1 : 0;
                job_fd[(size_t) jo] = efd;
                job_off[(size_t) jo] = eoff;
                if (is_file) any_file_miss = true;
                if (per_exp) {
                    const auto& lf = lay.fmt[(size_t) d.layers];
                    NativeFmt ef;
                    std::string ferr;
                    if (!native_fmt(lay.gu_type(d.layers, e), lay.d_type(d.layers, e), lf.n_embd, lf.n_ff, ef, ferr,
                                    lf.swiglu_limit, lay.up_type(d.layers, e))) {
                        d.failed = true;
                        d.fail = "unsupported per-expert format for CPU decode";
                        d.fail_layer = d.layers;
                        d.fail_expert = e;
                        return;
                    }
                    per_fmts.push_back(ef);
                    nj.fmt = &per_fmts.back();
                } else {
                    nj.fmt = nullptr;
                }
            }
            ExpertJobMulti& jb = d.jobs_multi[(size_t) jo];
            jb.act[jb.nt] = &d.act_multi[(size_t) t];
            jb.nact[jb.nt] = native ? d.nact_multi.data() + (size_t) t * act_stride : nullptr;
            jb.out[jb.nt] = row;
            ++jb.nt;
            ++d.multi_entries;
        }
    const auto c3 = std::chrono::steady_clock::now();
    ExpertPool::AfterDown adapt;
    if (d.row_adapter != nullptr)
        adapt = [&](const ExpertJobMulti& job, int t, const float* h) {
            const int64_t i = (job.out[t] - out) / H;   // the entry: its row and its expert
            if (const adapter::Factors* f = d.adapters->host(expert_place, d.row_adapter[i / k]))
                adapter::add_expert(*f, d.adapters->places().list[(size_t) expert_place], (int) ids[i], h, job.out[t]);
        };
    auto run_batch = [&](ExpertJobMulti* base, int count) {
        for (int j0 = 0; j0 < count; j0 += ExpertPool::kMaxSplitMulti)
            d.pool->run_split_multi_native(lay.fmt[(size_t) d.layers], base + j0,
                                           std::min(ExpertPool::kMaxSplitMulti, count - j0), !d.prompt,
                                           adapt ? &adapt : nullptr);
    };
    bool ran_staged = false;
    // Live 60W RTX silicon A/B proved forced O_DIRECT on decode SSD misses regressed
    // MXFP8 decode 4-8x (29.9 -> 7.6 tok/s) by bypassing the ~200 MiB hot page cache
    // while prefill O_DIRECT + IoBudgetPacer already keeps dual-GPU coexistence <= 0.11 GiB.
    if (false && any_file_miss && njobs > 0) {
        // Stop any in-flight CpuWarm job BEFORE touching DecodeSsdStager so warm_select cannot race prepare_layer.
        if (d.pool != nullptr) d.pool->idle_stop();
        if (!d.ssd_stager) d.ssd_stager = std::make_shared<DecodeSsdStager>();
        const auto io_cfg = basalt::prefill::resolve_decode_io_budget(
            basalt::platform::ram_reserve(), /*any_file=*/true,
            exp_flag("decode_ssd_io_mbps", -1.0), exp_flag("decode_ssd_io_burst_mib", -1.0),
            (int) exp_flag("decode_ssd_io_threads", -1.0), (int) exp_flag("decode_ssd_prefetch", -1.0));
        const size_t max_blob = (size_t) std::max<uint64_t>(lay.max_blob, lay.blob_bytes(d.layers));
        if (d.ssd_stager->configure(max_blob, io_cfg)) {
            ran_staged = true;
            // Deduplicate file-backed experts so an expert split across > MAXT rows is read once via O_DIRECT.
            std::vector<int32_t> file_experts;
            std::vector<SsdExpertReq> file_reqs;
            file_experts.reserve((size_t) njobs);
            file_reqs.reserve((size_t) njobs);
            for (int jo = 0; jo < njobs; ++jo) {
                if (!job_is_file[(size_t) jo]) continue;
                const int32_t e = job_expert[(size_t) jo];
                if (std::find(file_experts.begin(), file_experts.end(), e) != file_experts.end()) continue;
                file_experts.push_back(e);
                file_reqs.push_back(SsdExpertReq{e, job_fd[(size_t) jo], job_off[(size_t) jo],
                                                 (size_t) lay.blob_size(d.layers, e),
                                                 d.jobs_multi[(size_t) jo].blob});
            }
            DecodeSsdStager::PreparedPrefetch prep;
            d.ssd_stager->prepare_layer((int) d.layers, file_experts.data(), (int) file_experts.size(), prep);

            auto find_ready = [&](int32_t e) -> const uint8_t* {
                for (int r = 0; r < prep.n_ready; ++r)
                    if (prep.ready[r].expert == e) return prep.ready[r].ptr;
                return nullptr;
            };
            auto find_pending = [&](int32_t e) -> int {
                for (int p = 0; p < prep.n_pending; ++p)
                    if (prep.pending[p].expert == e) return p;
                return -1;
            };

            std::vector<ExpertJobMulti> ready_jobs;
            std::vector<int> pending_job_idx;
            std::vector<int> pending_slot_idx;
            ready_jobs.reserve((size_t) njobs);
            for (int jo = 0; jo < njobs; ++jo) {
                if (!job_is_file[(size_t) jo]) {
                    ready_jobs.push_back(d.jobs_multi[(size_t) jo]);
                    continue;
                }
                const int32_t e = job_expert[(size_t) jo];
                if (const uint8_t* rptr = find_ready(e)) {
                    ExpertJobMulti jcopy = d.jobs_multi[(size_t) jo];
                    jcopy.blob = rptr;
                    ready_jobs.push_back(jcopy);
                } else if (const int pi = find_pending(e); pi >= 0) {
                    pending_job_idx.push_back(jo);
                    pending_slot_idx.push_back(pi);
                }
            }
            std::vector<SsdExpertReq> unprefetched;
            unprefetched.reserve(file_reqs.size());
            for (const SsdExpertReq& r : file_reqs) {
                if (find_ready(r.expert) != nullptr || find_pending(r.expert) >= 0) continue;
                unprefetched.push_back(r);
            }
            std::sort(unprefetched.begin(), unprefetched.end(), [](const SsdExpertReq& a, const SsdExpertReq& b) {
                if (a.fd != b.fd) return a.fd < b.fd;
                if (a.off != b.off) return a.off < b.off;
                return a.expert < b.expert;
            });

            // 1. Run RAM + already-landed prefetch hits IMMEDIATELY while in-flight matched prefetch reads finish.
            if (!ready_jobs.empty()) run_batch(ready_jobs.data(), (int) ready_jobs.size());

            // 2. Finish matched in-flight prefetch reads; overlap pending prefetch compute with Wave 0 (or next-layer prefetch).
            const uint8_t* pending_ptrs[DecodeSsdStager::kMaxPrefetchSlots] = {};
            if (prep.n_pending > 0 || prep.n_ready > 0) d.ssd_stager->wait_prefetch_done(prep, pending_ptrs);

            std::vector<ExpertJobMulti> pending_jobs;
            pending_jobs.reserve(pending_job_idx.size());
            for (size_t m = 0; m < pending_job_idx.size(); ++m) {
                ExpertJobMulti jcopy = d.jobs_multi[(size_t) pending_job_idx[m]];
                if (pending_ptrs[pending_slot_idx[m]] != nullptr) jcopy.blob = pending_ptrs[pending_slot_idx[m]];
                pending_jobs.push_back(jcopy);
            }

            const int n_unpre = (int) unprefetched.size();
            if (n_unpre == 0) {
                // pending_jobs reads from pre_bank_; finish its CPU matmuls BEFORE overwriting pre_bank_ with layer l+1!
                if (!pending_jobs.empty()) run_batch(pending_jobs.data(), (int) pending_jobs.size());
                (void) d.ssd_stager->trigger_armed_prefetch();
            } else {
                const int n_waves = (n_unpre + DecodeSsdStager::kWaveSlots - 1) / DecodeSsdStager::kWaveSlots;
                const int w0_n = std::min(DecodeSsdStager::kWaveSlots, n_unpre);
                d.ssd_stager->start_wave(0, unprefetched.data(), w0_n);
                if (!pending_jobs.empty()) run_batch(pending_jobs.data(), (int) pending_jobs.size());

                std::vector<ExpertJobMulti> wave_jobs;
                wave_jobs.reserve((size_t) njobs);
                for (int w = 0; w < n_waves; ++w) {
                    SsdExpertReq w_items[DecodeSsdStager::kWaveSlots];
                    const uint8_t* w_ptrs[DecodeSsdStager::kWaveSlots] = {};
                    const int got = d.ssd_stager->wait_wave(w & 1, w_items, w_ptrs);
                    if (w + 1 < n_waves) {
                        const int off_next = (w + 1) * DecodeSsdStager::kWaveSlots;
                        const int wn = std::min(DecodeSsdStager::kWaveSlots, n_unpre - off_next);
                        d.ssd_stager->start_wave((w + 1) & 1, unprefetched.data() + off_next, wn);
                    } else {
                        // Final NVMe wave landed: overlap layer l+1 predictive O_DIRECT prefetch with this wave's CPU GEMV!
                        (void) d.ssd_stager->trigger_armed_prefetch();
                    }
                    wave_jobs.clear();
                    for (int jo = 0; jo < njobs; ++jo) {
                        if (!job_is_file[(size_t) jo]) continue;
                        const int32_t e = job_expert[(size_t) jo];
                        for (int m = 0; m < got; ++m) {
                            if (w_items[m].expert == e) {
                                ExpertJobMulti jcopy = d.jobs_multi[(size_t) jo];
                                if (w_ptrs[m] != nullptr) jcopy.blob = w_ptrs[m];
                                wave_jobs.push_back(jcopy);
                                break;
                            }
                        }
                    }
                    if (!wave_jobs.empty()) run_batch(wave_jobs.data(), (int) wave_jobs.size());
                }
            }
        }
    }
    if (!ran_staged) {
        if (d.ssd_stager != nullptr && d.ssd_stager->has_active_prefetch()) {
            if (d.pool != nullptr) d.pool->idle_stop();
            d.ssd_stager->cancel_prefetch();
        }
        run_batch(d.jobs_multi.data(), njobs);
    }
    if (peer_ok && !ext) {         // multi-GPU: the second GPU's rows, into the same mapped rows
        std::string perr;
        if (!d.peer->finish(out, perr)) {
            basalt::log::error("basalt", "%s (layer %lld)", perr.c_str(), (long long) d.layers);
            d.failed = true;
            d.fail = "the peer GPU's experts failed";
            d.fail_layer = d.layers;
            return;
        }
    }
    const auto c4 = std::chrono::steady_clock::now();
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    d.ms_plan += ms(c0, c1);
    d.ms_actq += ms(c1, c2);
    d.ms_jobs += ms(c2, c3);
    d.ms_run += ms(c3, c4);
    if (njobs > 0 && n_tok > 12 && !d.fixed_costs) d.cpu_us_expert += 0.02 * (1e3 * ms(c3, c4) / (double) njobs - d.cpu_us_expert);   // (what the pool took a job: a wide window's)
    d.multi_misses += njobs;
    ++d.layers;
    d.experts += n_tok * k;
}

void expert_hit_run(void* user, void* stream, HitPhase phase, const int32_t* ids, int64_t k) {
    ExpertDispatch& d = *(ExpertDispatch*) user;
    if (d.failed) return;
    cudaStream_t cs = (cudaStream_t) stream;

    if (phase == HitPhase::Launch) {
        d.decided = false;
        d.hit_pending = false;
        if (!d.hits_ready() || ids == nullptr || k <= 0) return;
        if ((int64_t) d.is_hit.size() < k) d.is_hit.resize((size_t) k);

        // ================================ THE DECISION, ONCE, ON THIS LAYER'S IDS ================================
        //
        // Every routed expert is asked of the cache.  Resident -> the GPU computes it.  Not resident -> it is
        // admitted and filled if there is room (which makes it a hit on THIS call, because the fill and the
        // kernel are on one stream in that order), and otherwise it stays a miss for the CPU.
        d.n_hits = 0;
        for (int64_t i = 0; i < k; ++i) {
            const int64_t e = ids[i];
            d.is_hit[(size_t) i] = 0;
            if (e < 0 || e >= d.n_expert) continue;   // out of range: the pool refuses it, with a message
            int32_t slot = d.cache->slot_of(d.layers, e);
            if (slot == kNotResident) {
                const int32_t cand = d.cache->admit(d.layers, e);
                if (cand == kNotResident) {
                    ++d.cache_refused;
                    continue;
                }
                // `blob` is asked ONLY for an expert about to be filled, so the source's read counter stays a
                // count of distinct experts moved rather than of looks.
                const uint8_t* b = d.src->blob(d.layers, e);
                std::string ferr;
                if (b == nullptr || !d.cache->fill_slot(cand, b, cs, ferr, (int64_t) basalt::kernels::cpu::expert_layout().blob_size(d.layers, e))) {
                    d.failed = true;
                    d.fail = "the expert cache could not fill a slot";
                    d.fail_layer = d.layers;
                    d.fail_expert = e;
                    return;
                }
                ++d.cache_admitted;
                slot = cand;
            } else {
                ++d.cache_hits;
            }
            d.is_hit[(size_t) i] = 1;
            d.h_slot[(size_t) d.n_hits] = slot;
            d.h_dst[(size_t) d.n_hits] = (int32_t) i;
            ++d.n_hits;
        }
        d.decided = true;
        if (d.n_hits <= 0) return;   // nothing resident yet: no GPU work, and nothing for `Combine` to add

        const size_t list_bytes = (size_t) d.n_hits * sizeof(int32_t);
        // `hit_out` is ZEROED rather than overwritten: the kernel writes only the rows this layer's hits own,
        // so a row that was a hit last layer and a miss this one would still hold last layer's expert and
        // `add_inplace` would sum it in.  Finite, plausible, wrong.
        if (cudaMemsetAsync(d.hit_out, 0, (size_t) d.parts_elems * sizeof(float), cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_slot, d.h_slot.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess ||
            cudaMemcpyAsync(d.d_dst, d.h_dst.data(), list_bytes, cudaMemcpyHostToDevice, cs) != cudaSuccess) {
            d.hit_fail = "the hit list could not be staged";
            d.failed = true;
            d.fail = d.hit_fail;
            return;
        }
        // The activation is quantized HERE rather than reused from `s.moe.x_q8_0`, which `post[l-1]` wrote from
        // the PREVIOUS layer's `mixed`.  `pre[l]` has since overwritten `mixed`, so that buffer is a layer stale
        // - and a stale activation produces a perfectly finite expert for the wrong input.
        // **THE SCALED QUANTIZER, SO A HIT REPRODUCES A MISS.**  The CPU pool quantizes this same
        // activation with `act_quant_q8_1` and multiplies by the fp32 `ActQ::scale`; `quantize_q8_0` writes
        // an fp16 `d` instead, which differs by up to 2^-11 relative per chunk.  `quantize_q8_0_scaled` adopts
        // the CPU's rule and scale, and the kernel takes the fp32 array.  Falling back to fp16 `d` would
        // reintroduce the divergence, so the scales are required here rather than optional.
        if (d.x_q8_0_hit_scale == nullptr) {
            d.failed = true;
            d.fail = "the hit path has no fp32 activation scales";
            return;
        }
        // the layer's width: its activation row, the q8_0 blocks and the scales are sized by it (token_path.cpp)
        basalt::kernels::quantize_q8_0_scaled(d.mixed, d.x_q8_0_hit, d.x_q8_0_hit_scale,
                                              (int64_t) basalt::kernels::cpu::expert_layout().fmt[(size_t) d.layers].n_embd, cs);
        basalt::kernels::moe_hit_grouped_s2(d.cache_base, d.d_slot, d.d_dst, d.n_hits, d.cache_blob,
                d.x_q8_0_hit, d.hit_scratch, d.hit_out, cs, d.x_q8_0_hit_scale);
        d.hit_pending = true;
        if (d.hit_done != nullptr) {
            cudaEventRecord((cudaEvent_t) d.hit_done, cs);
            // ONE driver entry here: if the work was waiting for the host to enter the driver, this is what lets it
            // start while the pool runs.
            (void) cudaEventQuery((cudaEvent_t) d.hit_done);
        }
        return;
    }

    // Combine: `parts += hit_out`, stream-ordered after the misses were copied into `parts`.
    if (!d.hit_pending) return;
    d.hit_pending = false;
    // Did the GPU get the hit work done while the CPU was in the pool?  This query is itself a driver entry,
    // so it is the LAST chance to observe a late start: a NOT-READY here means the work had not finished by the
    // time the pool returned, and with no poke in front of it that can only be because it began after.
    if (d.hit_done != nullptr) {
        if (cudaEventQuery((cudaEvent_t) d.hit_done) == cudaSuccess) ++d.hit_ready;
        else ++d.hit_late;
    }
    basalt::kernels::add_inplace(d.parts_out, d.hit_out, d.parts_elems, cs);
}

// ================================ THE RESIDENT ARENA ================================

}  // namespace basalt::core

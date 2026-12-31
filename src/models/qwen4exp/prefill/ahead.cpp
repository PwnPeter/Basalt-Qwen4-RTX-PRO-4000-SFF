#include "run.hpp"
#include "cpu_prefill_policy.hpp"
#include "io_budget_pacer.hpp"
#include "ssd_lookahead_policy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/core/peer_experts.hpp"
#include <algorithm>
#include <utility>
#include <vector>

namespace basalt::prefill {
using namespace detail;

// A chunk below stream_all_min(): each layer's MoE half also runs the next layer's router on its FFN rows, and the
// experts that guess gives more rows than the CPU share takes (most first; not resident, not the peer's) are
// copied ahead into the ring's slots past STAGE for that layer's parity, once this layer has every input of its
// combine (the CPU's and the peer's rows cross the same link): the link then works through this layer's end and
// the next one's attention half, when it would idle.
// Under MXFP8 / SSD tiering, 2-layer lookahead stages layer L hits from `m.ahead_stager` straight into GPU ring slots,
// starts non-blocking O_DIRECT prefetch in `m.stager`'s dedicated prefetch lane for any remaining layer L unpinned/file
// experts (overlapped with layer L's attention), and starts non-blocking O_DIRECT reads for layer L + 1 in
// `m.ahead_stager`. NVFP4 full-RAM residency has zero file-backed experts and pays zero extra host allocation.
bool Prefill::Run::Chunk::copy_ahead(int64_t L) {
    if (ahead_n <= 0 || L >= c_le || m.guess_layer != L || skip_last_layer_tail(L)) return true;
    // a layer whose K/V streams from the host uploads it on the compute stream: no copies ahead of it
    if (core::is_qsa_layer(g, L)) {
        int64_t qi = 0;
        for (int64_t i = 0; i < L; ++i) qi += core::is_qsa_layer(g, i) ? 1 : 0;
        if (ss.qsa_states[(size_t) qi].kv_mode == 1) return true;
    }
    if (m.ahead_ev == nullptr && cudaEventCreateWithFlags(&m.ahead_ev, cudaEventDisableTiming) != cudaSuccess) {
        m.ahead_ev = nullptr;
        return true;
    }
    const int32_t row_cap =
        owner.cpu_pool_ != nullptr ? cpu_prefill_row_cap(m.link_gbps, lay0.max_blob) : basalt::kernels::cpu::MAXT;
    auto is_res = [&](int64_t layer, int32_t e) {
        if (m.host_res[(size_t) layer * m.g->n_expert + e] >= 0) return true;
        if (ppc && ppc->peer && ppc->peer->has(layer, e)) return true;
        if (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(layer, e)) return true;
        return false;
    };
    auto is_pin = [&](int64_t layer, int32_t e) { return m.src->pinned(layer, e); };
    auto is_file = [&](int64_t layer, int32_t e) {
        int fd = -1;
        uint64_t off = 0;
        return m.src->file_extent(layer, e, fd, off);
    };
    const IoBudgetConfig io_cfg = resolve_io_budget(
        basalt::platform::ram_reserve(), /*any_file=*/true,
        core::exp_flag("ssd_io_mbps", -1.0), core::exp_flag("ssd_io_burst_mib", -1.0),
        (int) core::exp_flag("ssd_io_threads", -1.0), Stager::kIoThreads, Stager::kFileRing / 2);
    const int max_l2 = std::min({ahead_n, Stager::kFileRing / 2, io_cfg.max_l2_lookahead});
    const TwoLayerLookaheadPlan plan = plan_two_layer_lookahead(
        L, c_le, m.g->n_expert, row_cap, m.guess_rows.data(), nullptr, ahead_n, max_l2, is_res, is_pin, is_file);

    const int b = (int) (L & 1);
    std::vector<int32_t>& slot_of = m.ahead_slot[b];
    std::fill(slot_of.begin(), slot_of.end(), -1);
    m.ahead_layer[b] = L;

    const bool have_l2_for_L = m.ahead_stager && m.ahead_l2_layer == L &&
                               m.ahead_l2_job.size() == (size_t) m.g->n_expert;
    bool ordered_copy = false;
    auto order_copy = [&]() -> bool {
        if (ordered_copy) return true;
        if (cudaEventRecord(m.ahead_ev, m.cs) != cudaSuccess || cudaStreamWaitEvent(m.copy, m.ahead_ev, 0) != cudaSuccess) {
            err = "prefill: cannot order expert copies ahead";
            return false;
        }
        ordered_copy = true;
        return true;
    };

    int k = 0;
    std::vector<std::pair<int32_t, int32_t>> want_stage;   // (-rows, expert) for non-blocking prefetch lane
    for (const LookaheadPick& pick : plan.layer1) {
        if (k >= ahead_n) break;
        const int32_t e = pick.expert;
        const size_t bytes = (size_t) lay0.blob_size(L, e);
        if (pick.pinned) {
            const uint8_t* bl = m.src->blob(L, e);
            if (bl == nullptr) continue;
            if (!order_copy()) return false;
            const int sl = STAGE + b * ahead_n + k++;
            if (!stage(sl, {(int32_t) L, e, bl, -1, nullptr}, bytes, false, err)) return false;
            slot_of[(size_t) e] = sl;
            ++owner.stats_.experts_streamed;
            ++owner.stats_.experts_dma;
        } else if (pick.file_backed) {
            const int prev_job = have_l2_for_L ? m.ahead_l2_job[(size_t) e] : -1;
            if (prev_job >= 0) {
                const uint8_t* pinned_buf = m.ahead_stager->wait(prev_job);
                if (pinned_buf != nullptr) {
                    if (!order_copy()) return false;
                    const int sl = STAGE + b * ahead_n + k++;
                    if (!stage(sl, {(int32_t) L, e, pinned_buf, -1, nullptr}, bytes, false, err)) return false;
                    if (m.ahead_stager->issued_one(prev_job, m.copy) != cudaSuccess) {
                        err = "prefill: ahead host buffer release failed";
                        return false;
                    }
                    slot_of[(size_t) e] = sl;
                    ++owner.stats_.experts_streamed;
                    continue;
                }
            }
            want_stage.emplace_back(-pick.rows, e);
        }
    }

    if (have_l2_for_L || (m.ahead_stager && m.ahead_l2_layer >= 0)) {
        m.ahead_stager->finish();
        m.ahead_l2_layer = -1;
    }

    // Also include any unpinned non-file (pageable RAM) predicted experts not already copied into GPU slots.
    for (int32_t e = 0; e < (int32_t) m.g->n_expert; ++e) {
        const int32_t c = m.guess_rows[(size_t) e];
        if (c <= row_cap || slot_of[(size_t) e] >= 0 || is_res(L, e) || is_pin(L, e) || is_file(L, e)) continue;
        want_stage.emplace_back(-c, e);
    }
    std::sort(want_stage.begin(), want_stage.end());

    // Start non-blocking O_DIRECT / host lookahead prefetch for the hottest remaining layer-L unpinned/file experts
    // while layer L-1's combine and layer L's attention run on the GPU (zero launch-thread stall).
    m.ahead_pre_layer = -1;
    if (m.stager != nullptr && !want_stage.empty()) {
        if (m.ahead_pre_job.size() != (size_t) m.g->n_expert) m.ahead_pre_job.assign((size_t) m.g->n_expert, -1);
        else std::fill(m.ahead_pre_job.begin(), m.ahead_pre_job.end(), -1);
        std::vector<Stager::Job> pre_js;
        std::vector<int32_t> pre_experts;
        const size_t pre_cap = std::min<size_t>(want_stage.size(), (size_t) Stager::kPrefetchSlots);
        pre_js.reserve(pre_cap);
        pre_experts.reserve(pre_cap);
        for (size_t i = 0; i < want_stage.size() && (int) pre_js.size() < Stager::kPrefetchSlots; ++i) {
            const int32_t e = want_stage[i].second;
            const uint8_t* bl = m.src->blob(L, e);
            if (bl == nullptr) continue;
            pre_js.push_back(make_job(*m.src, L, e, bl, (size_t) lay0.blob_size(L, e)));
            pre_experts.push_back(e);
        }
        if (!pre_js.empty()) {
            // Order selected lookahead jobs by ascending (fd, off) for sequential NVMe LBA access.
            const std::vector<size_t> ord = order_jobs_by_lba(pre_js.data(), pre_js.size());
            std::vector<Stager::Job> sorted_pre;
            sorted_pre.reserve(pre_js.size());
            for (size_t idx = 0; idx < ord.size(); ++idx) {
                sorted_pre.push_back(pre_js[ord[idx]]);
                m.ahead_pre_job[(size_t) pre_experts[ord[idx]]] = (int32_t) idx;
            }
            m.ahead_pre_layer = L;
            m.stager->start_prefetch(std::move(sorted_pre));
        }
    }

    // Start non-blocking O_DIRECT 2-layer lookahead for layer L + 1 file-backed SSD experts in `m.ahead_stager`.
    if (!plan.layer2.empty()) {
        std::vector<Stager::Job> l2_js;
        std::vector<int32_t> l2_experts;
        const int l2_cap = std::min((int) plan.layer2.size(), Stager::kFileRing);
        l2_js.reserve((size_t) l2_cap);
        l2_experts.reserve((size_t) l2_cap);
        for (const LookaheadPick& pick : plan.layer2) {
            if ((int) l2_experts.size() >= l2_cap) break;
            const uint8_t* bl = m.src->blob(pick.layer, pick.expert);
            if (bl == nullptr) continue;
            l2_js.push_back(make_job(*m.src, pick.layer, pick.expert, bl, (size_t) lay0.blob_size(pick.layer, pick.expert)));
            l2_experts.push_back(pick.expert);
        }
        if (!l2_js.empty()) {
            const std::vector<size_t> ord = order_jobs_by_lba(l2_js.data(), l2_js.size());
            std::vector<Stager::Job> sorted_l2;
            sorted_l2.reserve(l2_js.size());
            m.ahead_l2_job.assign((size_t) m.g->n_expert, -1);
            for (size_t idx = 0; idx < ord.size(); ++idx) {
                sorted_l2.push_back(l2_js[ord[idx]]);
                m.ahead_l2_job[(size_t) l2_experts[ord[idx]]] = (int32_t) idx;
            }
            if (!m.ahead_stager) {
                m.ahead_stager = std::make_unique<Stager>();
                m.ahead_stager->init((size_t) MAXBLOB(), 2);
            }
            m.ahead_stager->start(std::move(sorted_l2));
            m.ahead_l2_layer = L + 1;
        }
    }
    return true;
}

}  // namespace basalt::prefill

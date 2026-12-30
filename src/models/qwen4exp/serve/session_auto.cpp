// src/models/qwen4exp/serve/session_auto.cpp - adaptive `--drafter auto` batch tap deferral and concurrent hybrid
// Block (`dflash2` / `dmtp`) <-> native `MTP` batch drafting over `Session`.
#include "basalt/core/diag.hpp"
#include "basalt/platform/clock.hpp"
#include "session.hpp"

#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

namespace session_auto_detail {

template <class Less>
void sort_small(int* v, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int x = v[i];
        int j = i;
        for (; j > 0 && less(x, v[j - 1]); --j) v[j] = v[j - 1];
        v[j] = x;
    }
}

constexpr float kPartialResidencyBatchScale = 1.4f;

}  // namespace session_auto_detail

Result Session::decode_kept_auto_taps(basalt::model::ModelSession* const* sessions, int n, int kc,
                                      bool batch_early_df, std::string& err) {
    Engine& rt = e_;
    Engine::Chain& ch = rt.chain(kc);
    if (rt.df_on && !batch_early_df) {
        const uint16_t* taps_ov = rt.multi_gpu ? rt.df_tap_dev[rt.pipe_batch_on ? (kc & 1) : 0] : nullptr;
        const basalt::core::OnDevice on_df(0);
        int sb[basalt::kernels::kVerifyMaxT], r0[basalt::kernels::kVerifyMaxT], nn[basalt::kernels::kVerifyMaxT];
        int64_t p0[basalt::kernels::kVerifyMaxT];
        int n_blk = 0;
        for (int i = 0; i < n; ++i) {
            const Session& s = *static_cast<Session*>(sessions[i]);
            if (s.next_drafter_ == DrafterKind::Mtp && !s.reading_win_) {
                if (!rt.dflash2.defer_taps(s.b_, s.r0_, s.kept_, s.pos0_, ch.v0->stream(), err, taps_ov))
                    return {Status::Error, err};
            } else {
                if (!rt.dflash2.flush_deferred(s.b_, ch.v0->stream(), err)) return {Status::Error, err};
                sb[n_blk] = s.b_;
                r0[n_blk] = s.r0_;
                nn[n_blk] = s.kept_;
                p0[n_blk] = s.pos0_;
                ++n_blk;
            }
        }
        if (n_blk == n) {
            if (!rt.dflash2.commit_window(sb, r0, nn, p0, n_blk, ch.v0->stream(), err, taps_ov))
                return {Status::Error, err};
        } else {
            for (int i = 0; i < n_blk; ++i)
                if (!rt.dflash2.commit(0, sb[i], r0[i], nn[i], p0[i], ch.v0->stream(), err, taps_ov))
                    return {Status::Error, err};
        }
    }
    if (rt.dm_on) {
        int sb[basalt::kernels::kVerifyMaxT], r0[basalt::kernels::kVerifyMaxT], nn[basalt::kernels::kVerifyMaxT];
        int64_t p0[basalt::kernels::kVerifyMaxT];
        int n_blk = 0;
        for (int i = 0; i < n; ++i) {
            const Session& s = *static_cast<Session*>(sessions[i]);
            if (s.next_drafter_ == DrafterKind::Mtp && !s.reading_win_) {
                if (!rt.dmtp.defer_taps(s.b_, s.r0_, s.kept_, s.pos0_, ch.v0->stream(), err))
                    return {Status::Error, err};
            } else {
                if (!rt.dmtp.flush_deferred(s.b_, ch.v0->stream(), err)) return {Status::Error, err};
                sb[n_blk] = s.b_;
                r0[n_blk] = s.r0_;
                nn[n_blk] = s.kept_;
                p0[n_blk] = s.pos0_;
                ++n_blk;
            }
        }
        if (n_blk == n) {
            if (!rt.dmtp.commit_window(sb, r0, nn, p0, n_blk, ch.v0->stream(), err)) return {Status::Error, err};
        } else {
            for (int i = 0; i < n_blk; ++i)
                if (!rt.dmtp.commit(0, sb[i], r0[i], nn[i], p0[i], ch.v0->stream(), err))
                    return {Status::Error, err};
        }
    }
    return {};
}

Result Session::draft_batch_auto(Session* const* ss, const int* ord, const int32_t* anchors, const int64_t* pos,
                                 const int* want, int count, int nfull, int dc, Clock::time_point d0) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    Engine& rt = e_;
    Engine::Chain& ch = rt.chain(dc);
    std::string err;

    int64_t max_ctx_pos = 0;
    bool any_think = false;
    double min_acc = 1.0;
    for (int ci = 0; ci < count; ++ci) {
        Session& s = *ss[ord[ci]];
        max_ctx_pos = std::max(max_ctx_pos, pos[ord[ci]]);
        if (ci < nfull && anchors != nullptr && s.kept_ > 0 && anchors[ord[ci]] != ch.out[s.r0_ + s.kept_ - 1])
            rt.slot_arbiter(s.b_).observe_tokens(&anchors[ord[ci]], 1);
        const SlotArbiter& arb = rt.slot_arbiter(s.b_);
        any_think = any_think || arb.think.in_think;
        if (!s.reading_win_) min_acc = std::min(min_acc, arb.current_acc());
    }
    int block_ord[MR], mtp_ord[MR];
    int n_blk = 0, n_mtp = 0;
    const int conc_n = std::max(count, rt.slots_running_);
    for (int ci = 0; ci < count; ++ci) {
        Session& s = *ss[ord[ci]];
        s.n_dr_ = 0;
        if (ci < nfull) {
            if (anchors != nullptr && s.kept_ > 0 && anchors[ord[ci]] != ch.out[s.r0_ + s.kept_ - 1]) {
                s.next_drafter_ =
                    rt.slot_arbiter(s.b_).choose(conc_n, rt.o.reproducible, &rt.conc_arbiter_, max_ctx_pos, any_think, min_acc);
            }
            if (s.next_drafter_ == DrafterKind::Mtp) {
                if (is_block_drafter(s.last_drafter_)) rt.batch_skip_timing_ = true;
                s.last_drafter_ = DrafterKind::Mtp;
                mtp_ord[n_mtp++] = ord[ci];
            } else {
                if (!is_block_drafter(s.last_drafter_)) rt.batch_skip_timing_ = true;
                s.last_drafter_ = s.next_drafter_;
                block_ord[n_blk++] = ord[ci];
            }
            s.since_draft_ = 0;
        } else {
            ++s.since_draft_;
        }
    }

    const bool resident = experts_all_resident();
    const float bscale = resident ? 1.0f : session_auto_detail::kPartialResidencyBatchScale;
    for (int i = 0; i < count; ++i) ss[i]->batch_scale_ = bscale;
    const cudaStream_t st = ch.v0->stream();
    const int64_t HCN = (int64_t) rt.g.hc * rt.g.n_embd;

    if (rt.df_on) {
        // 1. Launch DFlash-2 cohort on ch.v0->stream() first so it overlaps with MTP defer/draft_slots on mtp.cs_.
        if (n_blk > 0) {
            session_auto_detail::sort_small(block_ord, n_blk, [&](int x1, int x2) { return ss[x1]->b_ < ss[x2]->b_; });
            int sb[MR];
            int32_t an[MR];
            int64_t ps[MR];
            basalt::kernels::CandidateDraw dr_cfg[MR];
            const float draw_scale = (float) basalt::core::exp_flag("df2_draw_temp", 0.4);
            bool any_draw = false;
            const basalt::core::OnDevice on_df(0);
            for (int bi = 0; bi < n_blk; ++bi) {
                Session& s = *ss[block_ord[bi]];
                if (rt.dflash2.deferred_count(s.b_) > 0) rt.batch_skip_timing_ = true;
                if (!rt.dflash2.flush_deferred(s.b_, st, err)) return {Status::Error, err};
                sb[bi] = s.b_;
                an[bi] = anchors != nullptr ? anchors[block_ord[bi]] : ch.out[s.r0_ + s.kept_ - 1];
                ps[bi] = pos[block_ord[bi]];
                if (draw_scale > 0.0f && s.last_sp_.draw_drafts && !s.last_sp_.greedy && s.last_sp_.temperature > 0.0f) {
                    dr_cfg[bi].temperature = s.last_sp_.temperature * draw_scale;
                    dr_cfg[bi].seed = s.last_sp_.seed;
                    dr_cfg[bi].pos0 = ps[bi];
                    s.drawn_pos_ = ps[bi];
                    s.drawn_anchor_ = an[bi];
                    s.drawn_bank_ = rt.pipe_batch_on ? (dc & 1) : 0;
                    any_draw = true;
                }
            }
            if (!rt.dflash2.draft_batch(sb, an, ps, n_blk, st, err, any_draw ? dr_cfg : nullptr,
                                        rt.pipe_batch_on ? (dc & 1) : 0))
                return {Status::Error, err};
            const uint64_t gen = rt.dflash2.launch_gen();
            for (int bi = 0; bi < n_blk; ++bi) {
                Session& s = *ss[block_ord[bi]];
                s.take_i_ = bi;
                s.take_gen_ = gen;
                s.drawn_pending_ = dr_cfg[bi].temperature > 0.0f;
            }
        }
        // 2. Concurrently on mtp.cs_: keep MTP's circular standby ring warm for block/overflow slots (zero periodic
        //    prefill flushes!) and draft mtp_ord slots. When n_mtp == 0, read final_R_all() directly without keep_rows
        //    and order the next window on `st` via mtp.done_event() instead of host-blocking mtp.idle() — preserving
        //    pure DFlash-2's full async host/GPU overlap on C2!
        const float* Rw = n_mtp > 0 ? rt.mtp.keep_rows(ch.v0->final_R_all(), ch.rows, err) : ch.v0->final_R_all();
        if (Rw == nullptr) return {Status::Error, err};
        for (int bi = 0; bi < n_blk; ++bi) {
            Session& s = *ss[block_ord[bi]];
            int32_t picks[MR] = {};
            for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[block_ord[bi]];
            if (!rt.mtp.defer_rows_standby(s.b_, Rw + (size_t) s.r0_ * HCN, picks, s.kept_, s.pos0_, err))
                return {Status::Error, err};
        }
        for (int ci = nfull; ci < count; ++ci) {
            Session& s = *ss[ord[ci]];
            int32_t picks[MR] = {};
            for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
            if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
            if (!rt.mtp.defer_rows_standby(s.b_, Rw + (size_t) s.r0_ * HCN, picks, s.kept_, s.pos0_, err))
                return {Status::Error, err};
        }
        if (n_mtp > 0) {
            for (int mi = 0; mi < n_mtp; ++mi)
                if (rt.mtp.kept_end(ss[mtp_ord[mi]]->b_) >= 0) rt.batch_skip_timing_ = true;
            struct HostTh {
                basalt::core::MtpDrafter& m;
                float th;
                ~HostTh() { m.set_host_th(th); }
            } host_back{rt.mtp, rt.mtp.host_th()};
            if (host_back.th >= 0.0f) rt.mtp.set_host_th(bscale * host_back.th);
            bool one_pass = n_mtp >= 2;
            std::vector<basalt::core::MtpDrafter::SlotDraft> sd;
            std::vector<int32_t> pk;
            if (one_pass) {
                sd.resize((size_t) n_mtp);
                pk.assign((size_t) n_mtp * MR, 0);
                for (int mi = 0; mi < n_mtp; ++mi) {
                    Session& s = *ss[mtp_ord[mi]];
                    int32_t* picks = pk.data() + (size_t) mi * MR;
                    for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
                    if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[mtp_ord[mi]];
                    basalt::core::MtpDrafter::SlotDraft& d = sd[(size_t) mi];
                    d.id = s.b_; d.R_rows = Rw + (size_t) s.r0_ * HCN; d.T = s.rows_; d.tokens = picks; d.p = s.pos0_;
                    d.a = s.kept_ - 1; d.cap = want != nullptr ? want[mtp_ord[mi]] : 0; d.cum_th = bscale * s.mtp_cum_.th();
                    d.ple = rt.bslot_ss[0][(size_t) s.b_].get();
                    d.drafts = s.dr_; d.probs = s.dp_; d.n_drafts = &s.n_dr_;
                }
                one_pass = rt.mtp.slots_ok(sd.data(), n_mtp);
            }
            if (one_pass) {
                if (!rt.mtp.draft_slots(sd.data(), n_mtp, err, 0)) return {Status::Error, err};
                rt.mtp.set_cum_th(sd.back().cum_th);
                rt.mtp.set_draft_cap(0);
            } else {
                for (int mi = 0; mi < n_mtp; ++mi) {
                    Session& s = *ss[mtp_ord[mi]];
                    int32_t picks[MR] = {};
                    for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
                    if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[mtp_ord[mi]];
                    rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
                    rt.mtp.set_cum_th(bscale * s.mtp_cum_.th());
                    rt.mtp.set_draft_cap(want != nullptr ? want[mtp_ord[mi]] : 0);
                    int nd = 0;
                    const bool ok = rt.mtp.draft_seq(s.b_, Rw + (size_t) s.r0_ * HCN, s.rows_, picks, s.pos0_,
                                                     s.kept_ - 1, s.dr_, err, s.dp_, &nd);
                    rt.mtp.set_draft_cap(0);
                    if (!ok) return {Status::Error, err};
                    s.n_dr_ = nd;
                }
            }
            rt.mtp.set_ple_session(rt.rsp);
            if (!rt.mtp.idle(err)) return {Status::Error, err};
        } else {
            if (cudaEvent_t ev = rt.mtp.done_event()) cudaStreamWaitEvent(st, ev, 0);
            else if (!rt.mtp.idle(err)) return {Status::Error, err};
        }
        rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
        if (n_blk == 0 && !rt.commit_settle(dc, err)) return {Status::Error, err};
        return {};
    }

    // DMTP <-> MTP hybrid batch
    const float* Rw = rt.mtp.keep_rows(ch.v0->final_R_all(), ch.rows, err);
    if (Rw == nullptr) return {Status::Error, err};
    for (int bi = 0; bi < n_blk; ++bi) {
        Session& s = *ss[block_ord[bi]];
        if (!rt.dmtp.flush_deferred(s.b_, st, err)) return {Status::Error, err};
        int32_t picks[MR] = {};
        for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
        if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[block_ord[bi]];
        rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
        rt.mtp.set_cum_th(0.0f);
        rt.mtp.set_draft_cap(1);
        rt.mtp.set_async(true);
        const bool ok = rt.mtp.draft_seq(s.b_, Rw + (size_t) s.r0_ * HCN, s.rows_, picks, s.pos0_, s.kept_ - 1,
                                         s.dr_, err, nullptr, nullptr);
        rt.mtp.set_async(false);
        rt.mtp.set_draft_cap(0);
        if (!ok) return {Status::Error, err};
        if (cudaEvent_t ev = rt.mtp.done_event()) cudaStreamWaitEvent(st, ev, 0);
        if (!rt.dmtp.draft(s.b_, picks[s.kept_ - 1], pos[block_ord[bi]], st, err)) return {Status::Error, err};
        s.n_dr_ = rt.dmtp.take(st, s.dr_, s.dp_, MR);
    }
    for (int mi = 0; mi < n_mtp; ++mi) {
        Session& s = *ss[mtp_ord[mi]];
        int32_t picks[MR] = {};
        for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
        if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[mtp_ord[mi]];
        rt.mtp.set_ple_session(rt.bslot_ss[0][(size_t) s.b_].get());
        rt.mtp.set_cum_th(bscale * s.mtp_cum_.th());
        rt.mtp.set_draft_cap(want != nullptr ? want[mtp_ord[mi]] : 0);
        int nd = 0;
        const bool ok = rt.mtp.draft_seq(s.b_, Rw + (size_t) s.r0_ * HCN, s.rows_, picks, s.pos0_, s.kept_ - 1,
                                         s.dr_, err, s.dp_, &nd);
        rt.mtp.set_draft_cap(0);
        if (!ok) return {Status::Error, err};
        s.n_dr_ = nd;
    }
    for (int ci = nfull; ci < count; ++ci) {
        Session& s = *ss[ord[ci]];
        int32_t picks[MR] = {};
        for (int r = 0; r < s.rows_; ++r) picks[r] = ch.out[s.r0_ + r];
        if (anchors != nullptr && s.kept_ > 0 && s.kept_ <= MR) picks[s.kept_ - 1] = anchors[ord[ci]];
        if (!rt.mtp.defer_rows(s.b_, Rw + (size_t) s.r0_ * HCN, picks, s.kept_, s.pos0_, err))
            return {Status::Error, err};
    }
    rt.mtp.set_ple_session(rt.rsp);
    if (!rt.mtp.idle(err)) return {Status::Error, err};
    rt.bt_draft += std::chrono::duration<double, std::milli>(Clock::now() - d0).count();
    if (!rt.commit_settle(err)) return {Status::Error, err};
    return {};
}

}  // namespace basalt::models::qwen4exp::serve

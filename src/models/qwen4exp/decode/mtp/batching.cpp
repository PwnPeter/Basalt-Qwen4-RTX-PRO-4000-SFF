#include "common.hpp"
#include "basalt/models/qwen4exp/decode/mtp_scratch.hpp"

namespace basalt::core {

using namespace mtp_detail;

const float* MtpDrafter::keep_rows(const float* R_rows, int rows, std::string& err) {
    if (dead_) { err = kDeadMsg; return nullptr; }
    if (rkeep_ == nullptr || rows > basalt::kernels::kVerifyMaxT) { err = "mtp: no room to keep the window rows"; return nullptr; }
    const OnDevice on_device(device_);
    if (cudaMemcpyAsync(rkeep_, R_rows, (size_t) rows * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: keeping the window rows failed";
        return nullptr;
    }
    return rkeep_;
}

bool MtpDrafter::draft_seq(int id, const float* R_rows, int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts,
                           std::string& err, float* probs, int* n_drafts) {
    if (dead_) { err = kDeadMsg; return false; }
    // in place when the working K/V holds another sequence and the store holds this one's cells below its kept rows (or
    // the window) and has backed every cell the round writes; through the working K/V otherwise
    const int64_t ks = kept_start(id);
    const int64_t lo = ks >= 0 ? std::min(ks, p) : p;
    const bool here = in_place(id) && !work_holds(id) && view_ok(id, lo, p + T + max_t_ + 1);
    if (in_place(id)) ++view_count_[here ? 0 : work_holds(id) ? 1 : !view_holds(id, lo) ? 2 : 3];
    if (here ? !enter_view(id, err) || !flush(id, err) : !flush(id, err) || !use_store(id, err)) return false;
    const OnDevice on_device(device_);
    const size_t bytes = (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
    if (R_rows != window_R_) {
        // A kept window is disjoint. Only an overlapping slice needs the idle prompt input as scratch.
        const bool stage = overlap((uintptr_t) R_rows, (uintptr_t) window_R_, bytes);
        if ((stage && cudaMemcpyAsync(Rin_, R_rows, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) ||
            cudaMemcpyAsync((void*) window_R_, stage ? Rin_ : R_rows, bytes, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: staging the window rows failed";
            return false;
        }
    }
    return draft_rows(T, tokens, p, a, drafts, err, probs, n_drafts);
}

bool MtpDrafter::flush(int id, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    if (id < 0 || id >= (int) pend_tok_.size()) return true;
    if ((size_t) id < pend_ring_.size() && !pend_ring_[(size_t) id].empty()) {
        DeferredMtpRingMeta::FlushSpan spans[2];
        int32_t tk[kPendRows];
        bool had_overflow = false;
        int64_t first_pos = 0;
        const int ns = pend_ring_[(size_t) id].take_flush(spans, tk, had_overflow, first_pos);
        if (ns <= 0) return true;
        const int64_t last_end = spans[ns - 1].pos0 + spans[ns - 1].len;
        if (!(view_ && cur_ == id && view_ok(id, first_pos, last_end)) && !use_store(id, err)) return false;
        if (had_overflow && (size_t) id < store_lo_.size())
            store_lo_[(size_t) id] = std::max(store_lo_[(size_t) id], first_pos);
        const size_t HCN = (size_t) (g_->hc * g_->n_embd);
        for (int k = 0; k < ns; ++k) {
            if (!prefill_cur(pend_R_[(size_t) id] + (size_t) spans[k].ring_row * HCN,
                             tk + spans[k].tok_off, (int64_t) spans[k].len, spans[k].pos0, err))
                return false;
        }
        return true;
    }
    if (pend_tok_[(size_t) id].empty()) return true;
    std::vector<int32_t> tk;
    tk.swap(pend_tok_[(size_t) id]);
    // in place when st_ holds the store there and the rows' cells are backed
    const int64_t c0 = pend_cell0_[(size_t) id];
    if (!(view_ && cur_ == id && view_ok(id, c0, c0 + (int64_t) tk.size())) && !use_store(id, err)) return false;
    return prefill_cur(pend_R_[(size_t) id], tk.data(), (int64_t) tk.size(), pend_cell0_[(size_t) id], err);
}

bool MtpDrafter::defer_rows(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    if (id < 0 || id >= (int) pend_tok_.size()) { err = "mtp: no such K/V store"; return false; }
    if ((size_t) id < pend_ring_.size() && !pend_ring_[(size_t) id].empty()) {
        if (!flush(id, err)) return false;
    }
    std::vector<int32_t>& tk = pend_tok_[(size_t) id];
    if (!tk.empty() && (pend_cell0_[(size_t) id] + (int64_t) tk.size() != cell0 || (int64_t) tk.size() + n > kPendRows)) {
        if (!flush(id, err)) return false;
    }
    if (n > kPendRows) return catch_up(id, R_rows, next_tokens, n, cell0, err);
    const OnDevice on_device(device_);
    const size_t HCN = (size_t) (g_->hc * g_->n_embd);
    if (tk.empty()) pend_cell0_[(size_t) id] = cell0;
    if (cudaMemcpyAsync(pend_R_[(size_t) id] + tk.size() * HCN, R_rows, (size_t) n * HCN * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: keeping the window rows failed";
        return false;
    }
    tk.insert(tk.end(), next_tokens, next_tokens + n);
    return true;
}

bool MtpDrafter::defer_rows_standby(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (dead_) { err = kDeadMsg; return false; }
    if (id < 0 || id >= (int) pend_ring_.size()) { err = "mtp: no such K/V store"; return false; }
    if (n <= 0) return true;
    DeferredMtpRingMeta& ring = pend_ring_[(size_t) id];
    std::vector<int32_t>& tk = pend_tok_[(size_t) id];
    if (!tk.empty()) {
        if (pend_cell0_[(size_t) id] + (int64_t) tk.size() == cell0)
            ring.adopt_linear(pend_cell0_[(size_t) id], tk.data(), (int) tk.size());
        tk.clear();
    }
    DeferredMtpRingMeta::CopySpan spans[2];
    const int ns = ring.push(cell0, next_tokens, (int) n, spans);
    const OnDevice on_device(device_);
    const size_t HCN = (size_t) (g_->hc * g_->n_embd);
    for (int k = 0; k < ns; ++k) {
        if (cudaMemcpyAsync(pend_R_[(size_t) id] + (size_t) spans[k].dst_row * HCN,
                            R_rows + (size_t) spans[k].src_off * HCN,
                            (size_t) spans[k].len * HCN * sizeof(float),
                            cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
            err = "mtp: standby ring row copy failed";
            return false;
        }
    }
    return true;
}

bool MtpDrafter::catch_up(int id, const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (!flush(id, err) || !use_store(id, err)) return false;
    return prefill_cur(R_rows, next_tokens, n, cell0, err);
}


}

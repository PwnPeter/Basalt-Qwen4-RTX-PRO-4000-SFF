#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill {

/// Default O_DIRECT file-tier staging ring depth for MXFP8/SSD prefill (64 slots x ~2.1 MiB ~= 134 MiB, lazily
/// allocated only when file-backed experts exist, so NVFP4 full-RAM residency pays zero extra pinned host RAM).
inline constexpr int kSsdFileRingDepth = 64;
inline constexpr int kMemRingDepth = 32;

/// Selects the active Stager pinned ring depth from whether the batch has any file-backed (O_DIRECT) jobs.
inline constexpr int stager_ring_depth(bool any_file, int file_ring = kSsdFileRingDepth,
                                       int mem_ring = kMemRingDepth) {
    return any_file ? file_ring : mem_ring;
}

/// Threads of the next layer's prefetch lane. A file read blocks its thread, so each is a read in flight, up to the I/O
/// budget's; two keep up with copies out of RAM.
inline constexpr size_t prefetch_threads(size_t jobs, bool any_file, int io_threads, int copy_threads) {
    return std::min(jobs, (size_t) std::max(1, any_file ? io_threads : std::min(copy_threads, 2)));
}

/// Under `--ram-reserve-mib > 0` (e.g. 87040 MiB dual-GPU Strix Halo coexistence), never issue OS read-ahead hints
/// on file/mmap-backed expert blobs so Linux OS `Cached` page-cache delta stays near zero.
inline constexpr bool skip_willneed_for_ram_reserve(uint64_t ram_reserve_bytes) {
    return ram_reserve_bytes > 0;
}

/// Pure host-testable cache mapping `(backing_fd, file_identity)` -> `direct_fd`.
/// Detects OS descriptor reuse across files via `file_identity` and closes replaced/owned descriptors via `close_fn`.
class DirectFdTable {
public:
    using IdentityFn = std::function<bool(int, std::string&)>;
    using OpenFn = std::function<int(int)>;
    using CloseFn = std::function<void(int)>;

    DirectFdTable(IdentityFn id_fn, OpenFn open_fn, CloseFn close_fn)
        : id_fn_(std::move(id_fn)), open_fn_(std::move(open_fn)), close_fn_(std::move(close_fn)) {}

    ~DirectFdTable() { clear(); }
    DirectFdTable(const DirectFdTable&) = delete;
    DirectFdTable& operator=(const DirectFdTable&) = delete;

    int get_or_open(int backing_fd) {
        if (backing_fd < 0) return -1;
        std::string id;
        const bool has_id = id_fn_ && id_fn_(backing_fd, id);
        for (Entry& e : entries_) {
            if (e.backing_fd != backing_fd) continue;
            if (!has_id || !e.has_id || e.identity == id) return e.direct_fd;
            // The OS reused `backing_fd` for a different file: close stale direct descriptor and reopen.
            if (e.direct_fd >= 0 && close_fn_) close_fn_(e.direct_fd);
            e.identity = std::move(id);
            e.has_id = has_id;
            e.direct_fd = open_fn_ ? open_fn_(backing_fd) : -1;
            return e.direct_fd;
        }
        const int dfd = open_fn_ ? open_fn_(backing_fd) : -1;
        entries_.push_back({backing_fd, std::move(id), has_id, dfd});
        return dfd;
    }

    void clear() {
        if (close_fn_) {
            for (const Entry& e : entries_)
                if (e.direct_fd >= 0) close_fn_(e.direct_fd);
        }
        entries_.clear();
    }

    size_t size() const { return entries_.size(); }

private:
    struct Entry {
        int backing_fd = -1;
        std::string identity;
        bool has_id = false;
        int direct_fd = -1;
    };
    IdentityFn id_fn_;
    OpenFn open_fn_;
    CloseFn close_fn_;
    std::vector<Entry> entries_;
};

/// One scheduled lookahead expert transfer for layer `layer` (L+1 or L+2).
struct LookaheadPick {
    int64_t layer = -1;
    int32_t expert = -1;
    int32_t rows = 0;
    bool pinned = false;
    bool file_backed = false;
};

/// Result of 2-layer lookahead planning while layer `L - 1` completes:
/// - `layer1`: experts for layer `L` (both pinned RAM and file-backed SSD experts) to stage into GPU ring slots now.
/// - `layer2`: file-backed SSD experts for layer `L + 1` to start reading via O_DIRECT into pinned host staging
///   so they overlap across layer `L`'s attention + MoE.
struct TwoLayerLookaheadPlan {
    std::vector<LookaheadPick> layer1;
    std::vector<LookaheadPick> layer2;
};

/// Plans 2-layer lookahead expert staging for target layers `L` and `L + 1` (`L < layer_end`).
/// `is_resident(layer, e)` returns true if expert `e` is already in VRAM or on a peer GPU.
/// `is_pinned(layer, e)` returns true if expert `e` has a pinned RAM copy.
/// `is_file_backed(layer, e)` returns true if expert `e` lives in the model file (SSD tier).
template <class IsResident, class IsPinned, class IsFileBacked>
TwoLayerLookaheadPlan plan_two_layer_lookahead(int64_t L, int64_t layer_end, int64_t n_expert, int32_t row_cap,
                                               const int32_t* l1_guess_rows, const int32_t* l2_guess_rows,
                                               int max_l1_slots, int max_l2_file_slots, IsResident&& is_resident,
                                               IsPinned&& is_pinned, IsFileBacked&& is_file_backed) {
    TwoLayerLookaheadPlan plan;
    if (L < 0 || L >= layer_end || n_expert <= 0) return plan;

    if (max_l1_slots > 0 && l1_guess_rows != nullptr) {
        std::vector<LookaheadPick> cands;
        cands.reserve((size_t) std::min<int64_t>(n_expert, 64));
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            const int32_t c = l1_guess_rows[(size_t) e];
            if (c <= row_cap || is_resident(L, e)) continue;
            const bool pin = is_pinned(L, e);
            const bool fb = !pin && is_file_backed(L, e);
            if (!pin && !fb) continue;
            cands.push_back({L, e, c, pin, fb});
        }
        std::sort(cands.begin(), cands.end(), [](const LookaheadPick& a, const LookaheadPick& b) {
            if (a.rows != b.rows) return a.rows > b.rows;
            return a.expert < b.expert;
        });
        if ((int) cands.size() > max_l1_slots) cands.resize((size_t) max_l1_slots);
        plan.layer1 = std::move(cands);
    }

    const int64_t L2 = L + 1;
    if (max_l2_file_slots > 0 && L2 < layer_end) {
        std::vector<LookaheadPick> cands2;
        cands2.reserve((size_t) std::min<int64_t>(n_expert, 64));
        for (int32_t e = 0; e < (int32_t) n_expert; ++e) {
            if (is_resident(L2, e) || is_pinned(L2, e) || !is_file_backed(L2, e)) continue;
            const int32_t c = l2_guess_rows != nullptr ? l2_guess_rows[(size_t) e] : 1;
            if (l2_guess_rows != nullptr && c <= row_cap) continue;
            cands2.push_back({L2, e, c, false, true});
        }
        std::sort(cands2.begin(), cands2.end(), [](const LookaheadPick& a, const LookaheadPick& b) {
            if (a.rows != b.rows) return a.rows > b.rows;
            return a.expert < b.expert;
        });
        if ((int) cands2.size() > max_l2_file_slots) cands2.resize((size_t) max_l2_file_slots);
        plan.layer2 = std::move(cands2);
    }

    return plan;
}

}  // namespace basalt::prefill

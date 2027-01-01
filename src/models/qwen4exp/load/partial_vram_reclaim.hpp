// src/models/qwen4exp/load/partial_vram_reclaim.hpp - pure host-testable VRAM residency reclaim policy for
// single-GPU elastic-KV partial-resident models (e.g., MXFP8 33.2 GiB on 24 GiB VRAM).
//
// When all experts already fit in VRAM (full-resident NVFP4), this policy is a strict no-op.
// When a single GPU serves a partial-resident model with elastic KV (`kv_floor > 0`), the VMM segmented expert cache
// already yields tail segments on demand for late/first-request allocations (just like `batch_first_bytes`), so
// holding both `lb.first` (~68 MiB wide sampler + prompt late) and the extra auto-reserve margin above 352 MiB
// (still +52 MiB above `kQwen4expSmallCardReserveMib = 300 MiB`) permanently strands ~80 MXFP8 experts on SSD.
#pragma once

#include "basalt/models/vram_reserve.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp::generate {

inline constexpr int kPartialElasticReserveMib = 352;
static_assert(kPartialElasticReserveMib >= basalt::models::kQwen4expSmallCardReserveMib,
              "partial-resident elastic reserve must stay at or above the small-card safety floor");

struct PartialVramReclaimInput {
    bool single_gpu = false;
    bool serve = false;
    bool auto_cache = false;
    bool elastic_kv = false;
    bool partial_resident = false;
    bool vram_reserve_given = false;
    int current_reserve_mib = 0;
    int64_t lb_first_bytes = 0;
};

struct PartialVramReclaim {
    int new_reserve_mib = 0;
    int64_t reclaimed_reserve_bytes = 0;
    int64_t reclaimed_first_bytes = 0;

    int64_t total_reclaimed_bytes() const { return reclaimed_reserve_bytes + reclaimed_first_bytes; }
};

inline PartialVramReclaim compute_partial_vram_reclaim(const PartialVramReclaimInput& in) {
    PartialVramReclaim out{};
    out.new_reserve_mib = in.current_reserve_mib;
    if (!in.single_gpu || !in.serve || !in.auto_cache || !in.elastic_kv || !in.partial_resident) return out;
    if (in.lb_first_bytes > 0) out.reclaimed_first_bytes = in.lb_first_bytes;
    if (!in.vram_reserve_given && in.current_reserve_mib > kPartialElasticReserveMib) {
        out.new_reserve_mib = kPartialElasticReserveMib;
        out.reclaimed_reserve_bytes =
            (int64_t) (in.current_reserve_mib - kPartialElasticReserveMib) * (1ll << 20);
    }
    return out;
}

}  // namespace basalt::models::qwen4exp::generate

#pragma once

#include "basalt/kernels/cpu/expert.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

struct CpuJobSlice {
    int32_t offset = 0;
    int32_t nt = 0;
};

/// Maximum routed rows per cold RAM-resident expert that CPU prefill may absorb instead of streaming over PCIe.
/// On slow links (< 16 GB/s, e.g. PCIe 4.0 x4 at 7.2 GB/s), transferring one MXFP8 (~2.1 MB) or NVFP4 (~1.05 MB)
/// expert takes 146-292 us, whereas multi-core Zen 5 computes 16-24 rows in 60-115 us by splitting into <= MAXT jobs.
inline int32_t cpu_prefill_row_cap(double link_gbps, uint64_t blob_bytes) {
    constexpr int32_t kBase = basalt::kernels::cpu::MAXT;
    if (!(link_gbps > 0.0) || link_gbps >= 16.0) return kBase;
    constexpr uint64_t kLargeBlobBytes = 1400ull << 10;
    return blob_bytes > kLargeBlobBytes ? (3 * kBase) : (2 * kBase);
}

/// Partition `count` routed rows of a single expert into disjoint `<= max_t` slices for ExpertJobMulti.
inline std::vector<CpuJobSlice> cpu_prefill_job_slices(int32_t count, int32_t max_t = basalt::kernels::cpu::MAXT) {
    std::vector<CpuJobSlice> out;
    if (count <= 0 || max_t <= 0) return out;
    out.reserve((size_t) ((count + max_t - 1) / max_t));
    for (int32_t off = 0; off < count; off += max_t) {
        out.push_back(CpuJobSlice{off, std::min(max_t, count - off)});
    }
    return out;
}

}  // namespace basalt::prefill

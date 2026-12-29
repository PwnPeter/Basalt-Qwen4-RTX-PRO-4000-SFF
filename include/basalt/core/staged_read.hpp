#pragma once

#include <atomic>
#include <cstdint>

namespace basalt::core {

inline constexpr uint64_t kStageAlign = 4096;

// Read into a kStageAlign-aligned buffer with room for n + 2*kStageAlign. An unaligned extent
// starts inside the returned pages. The original buffered descriptor backs up the direct one.
// Returns null if both reads failed. The caller owns both descriptors and the storage.
const uint8_t* read_staged(int direct, int buffered, uint8_t* buf, uint64_t pos, uint64_t n,
                           std::atomic<uint64_t>* buffered_bytes = nullptr);

}  // namespace basalt::core

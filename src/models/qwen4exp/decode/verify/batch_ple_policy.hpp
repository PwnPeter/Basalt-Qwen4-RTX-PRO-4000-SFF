#pragma once

#include <cstdint>

namespace basalt::core {

enum class BatchPleSchedule {
    None,
    SyncBeforeLaunch,
    DeferPostLaunch,
    DeferAtLayer0,
};

/// Selects when batch decode gathers PLE host rows:
/// - `ar_on && lb == 0`: prefetch before launch, gather after graph launch before `ar_handoff()`.
/// - `!ar_on && lb == 0` (partial residency / `dm`, e.g. RTX PRO 4000): prefetch before launch, gather at Layer 0
///   after publishing Layer 0's `flagA`/`flagB` and before raising `*flag = 1`, hiding NVMe PLE latency behind Layer 0.
/// - `lb != 0`: gather synchronously before launch (stage 1 batch graphs do not carry a separate PLE wait flag).
inline BatchPleSchedule batch_ple_schedule(bool do_ple, bool ar_on, int64_t lb) {
    if (!do_ple) return BatchPleSchedule::None;
    if (lb != 0) return BatchPleSchedule::SyncBeforeLaunch;
    return ar_on ? BatchPleSchedule::DeferPostLaunch : BatchPleSchedule::DeferAtLayer0;
}

}  // namespace basalt::core

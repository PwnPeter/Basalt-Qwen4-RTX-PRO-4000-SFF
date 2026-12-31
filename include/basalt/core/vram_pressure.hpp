// Adapted from SmallTide, crates/smalltide-tide/src/vram_pressure.rs (MIT, Ryan Kojima). See NOTICE.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>

namespace basalt::core {

// The serving thread owns the clock and cache. Only slots actually unmapped for pressure count as yielded.
class VramPressureController {
public:
    using Time = std::chrono::steady_clock::time_point;
    static constexpr int64_t MiB = 1LL << 20;
    static constexpr int64_t step_bytes = 512 * MiB;
    static constexpr auto shrink_delay = std::chrono::seconds(2);
    static constexpr auto regrow_delay = std::chrono::seconds(12);

    struct Snapshot {
        int64_t total_bytes, free_bytes, external_bytes;
        int64_t baseline_slots, borrowed_kv_slots, live_slots, floor_slots, slot_bytes;
    };

    // Call once per round, including rounds where a loan or swap prevents a resize.
    bool should_poll(Time now, bool ready = true) {
        idle_since_ = last_round_;
        last_round_ = now;
        if (!ready) return false;
        if (last_ && now - *last_ < std::chrono::seconds(1)) return false;
        last_ = now;
        return true;
    }

    void interrupted() {
        low_.reset();
        clear_.reset();
    }

    bool restoring() const { return restoring_.has_value(); }
    int64_t yielded_slots() const { return yielded_; }

    // Ordinary KV returns must not silently undo a pressure cut. A pressure return also respects outstanding KV.
    int64_t ceiling(int64_t baseline_slots) const {
        return restoring_ ? std::min(*restoring_, baseline_slots) : std::max<int64_t>(0, baseline_slots - yielded_);
    }

    // Return a target in slots. The caller snaps it to complete segments and reports the actual change below.
    int64_t evaluate(Time now, const Snapshot& s) {
        restoring_.reset();
        const int64_t live = s.live_slots;
        if (s.total_bytes <= 0 || s.free_bytes < 0 || s.free_bytes > s.total_bytes || s.external_bytes < 0 ||
            s.external_bytes > s.total_bytes || s.slot_bytes <= 0 || live < 0 || live > s.baseline_slots ||
            s.borrowed_kv_slots < 0 || s.borrowed_kv_slots > s.baseline_slots) {
            interrupted();
            return live;
        }
        // A manual resize or wake may already have returned part of a previous cut.
        yielded_ = std::min(yielded_, s.baseline_slots - live);
        // Ignore the model, its KV and steady desktop usage.
        background_ = std::min(background_, s.external_bytes);
        const bool external = s.external_bytes - background_ >= 64 * MiB;
        const int64_t trigger = std::clamp<int64_t>((s.total_bytes / 1000 * 22) / MiB, 256, 2048) * MiB;
        const int64_t margin = trigger + 384 * MiB;
        const int64_t floor = std::max(s.floor_slots, s.baseline_slots / 4);
        const int64_t cap = s.baseline_slots - s.borrowed_kv_slots;
        if (!external && live == cap) normal_free_ = std::min(s.free_bytes, margin);
        if (external && s.free_bytes < trigger) {
            clear_.reset();
            if (!low_) low_ = now;
            if (live <= floor || (s.free_bytes >= trigger / 2 && now - *low_ < shrink_delay)) return live;
            const int64_t steps = (margin - s.free_bytes + step_bytes - 1) / step_bytes;
            const int64_t slots = 1 + (steps * step_bytes - 1) / s.slot_bytes;
            return std::max(floor, live - slots);
        }
        low_.reset();
        const int64_t missing = std::min(yielded_, cap - live);
        const int64_t room = s.free_bytes - (external ? margin : std::min(normal_free_, margin));
        if (missing <= 0 || room < s.slot_bytes || (room < step_bytes && room / s.slot_bytes < missing)) {
            clear_.reset();
            return live;
        }
        if (!clear_) clear_ = now;
        if (now - std::max(*clear_, idle_since_) < regrow_delay) return live;
        restoring_ = live + std::min(missing, room / s.slot_bytes);
        return *restoring_;
    }

    void resized(int64_t before, int64_t after) {
        yielded_ = std::max<int64_t>(0, yielded_ + before - after);
        restoring_.reset();
        interrupted();
    }

private:
    Time idle_since_{}, last_round_{};
    std::optional<Time> last_, low_, clear_;
    std::optional<int64_t> restoring_;
    int64_t background_ = INT64_MAX, normal_free_ = INT64_MAX, yielded_ = 0;
};

}  // namespace basalt::core

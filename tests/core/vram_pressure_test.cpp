#include "basalt/core/vram_pressure.hpp"

#include <cstdio>

namespace {
using Guard = basalt::core::VramPressureController;
using namespace std::chrono_literals;
constexpr int64_t MiB = Guard::MiB;
constexpr int64_t full = 10240;
constexpr Guard::Snapshot nvfp4{24576 * MiB, 160 * MiB, 300 * MiB, full, 0, full, 320, 2 * MiB};

int checks, failures;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL %s\n", what);
    }
}

struct Test {
    Guard controller;
    Guard::Snapshot s = nvfp4;

    int64_t poll(int second) {
        const auto now = Guard::Time{} + std::chrono::seconds(second);
        if (!controller.should_poll(now)) return s.live_slots;
        return controller.evaluate(now, s);
    }

    void apply(int64_t target) {
        controller.resized(s.live_slots, target);
        s.live_slots = target;
    }
};
}  // namespace

int main() {
    {
        Test t;
        check(t.poll(0) == full, "initial low free VRAM is not pressure");
        t.s.free_bytes = 0;
        for (int i = 1; i < 30; ++i) check(t.poll(i) == full, "own KV and graph allocations keep 10240 slots");
        t.s.external_bytes += 63 * MiB;
        check(t.poll(31) == full, "transient slack");
        t.s.external_bytes += MiB;
        check(t.poll(31) == full, "at most one sample per second");
        check(t.poll(32) == full - 512, "urgent low headroom releases two 512 MiB steps");
    }
    {
        Test t;
        t.poll(0);
        t.s.external_bytes += 600 * MiB;
        t.s.free_bytes = 440 * MiB;
        check(t.poll(1) == full && t.poll(2) == full, "debounce low headroom");
        t.s.free_bytes = 540 * MiB;
        check(t.poll(3) == full, "trigger boundary is clear");
        t.s.free_bytes = 440 * MiB;
        check(t.poll(4) == full && t.poll(5) == full, "fresh debounce after a clear sample");
        t.controller.interrupted();
        check(t.poll(6) == full && t.poll(7) == full && t.poll(8) == full - 256, "telemetry gap resets debounce");
        t.apply(full - 280);
        check(t.controller.ceiling(full) == full - 280, "segment rounding uses actual yield");
        t.s.free_bytes = 1000 * MiB;
        check(t.poll(10) == full - 280 && t.poll(23) == full - 280, "regrow retains external pressure margin");
        t.s.external_bytes = nvfp4.external_bytes;
        t.s.free_bytes = nvfp4.free_bytes + 560 * MiB;
        check(t.poll(24) == full - 280 && t.poll(35) == full - 280, "eleven clear seconds do not regrow");
        check(t.poll(36) == full - 280, "busy round restarts idle interval");
        check(t.poll(48) == full && t.controller.ceiling(full) == full, "quiet gap restores original low-reserve NVFP4");
        t.apply(full);
        check(t.controller.yielded_slots() == 0 && t.poll(60) == full, "no debt or immediate shrink after restoration");
    }
    {
        Test t;
        t.poll(0);
        t.s.external_bytes += 2048 * MiB;
        t.s.floor_slots = full - 17;
        check(t.poll(1) == full - 17, "prompt and victim floors survive urgent pressure");
        t.apply(full - 17);
        check(t.poll(2) == full - 17, "no repeated cut below floor");
        t.s.external_bytes = nvfp4.external_bytes;
        t.s.free_bytes = 4096 * MiB;
        t.s.borrowed_kv_slots = 44;
        t.s.live_slots -= 44;
        check(t.poll(3) == full - 61 && t.poll(15) == full - 44, "regrow excludes borrowed KV");
        check(t.controller.ceiling(full) == full - 44, "physical mapping respects the KV ceiling");
        t.apply(full - 47);
        check(t.controller.yielded_slots() == 3, "partial growth leaves pressure debt");
        check(t.poll(16) == full - 47 && t.poll(28) == full - 44, "last short segment can return");
        t.apply(full - 44);
        check(t.poll(50) == full - 44, "ordinary KV mappings do not become pressure debt");
        t.s.borrowed_kv_slots = full + 1;
        check(t.poll(64) == full - 44, "impossible KV readings cannot wrap");
    }
    {
        Test t;
        t.s.slot_bytes = 3 * MiB;
        t.poll(0);
        t.s.external_bytes += 512 * MiB;
        t.s.free_bytes = 269 * MiB;
        check(t.poll(1) == full - 342, "non-divisible slot sizes round up");
        t.s.external_bytes = -1;
        check(t.poll(2) == full, "unknown external use is not pressure");
        t.s.external_bytes = 1024 * MiB;
        t.s.free_bytes = 270 * MiB;
        check(t.poll(3) == full, "urgent threshold equality still debounces");
        t.s.live_slots = full / 4 + 1;
        check(t.poll(5) == full / 4, "minimum pool is one quarter of startup slots");
    }
    {
        Test t;
        t.poll(0);
        t.s.external_bytes += 768 * MiB;
        check(!t.controller.should_poll(Guard::Time{} + 1s, false), "a loan defers polling");
        check(t.poll(1) == full - 512, "a deferred poll does not consume the next safe round");
        t.apply(full - 512);
        t.s.external_bytes = nvfp4.external_bytes;
        t.s.free_bytes = nvfp4.free_bytes + 1024 * MiB;
        t.poll(2);
        t.controller.should_poll(Guard::Time{} + 13s, false);
        check(t.poll(14) == full - 512 && !t.controller.restoring(), "an unsafe round is not idle");
        t.s.external_bytes += 500 * MiB;
        t.s.free_bytes = 500 * MiB;
        t.poll(26);
        t.s.external_bytes = nvfp4.external_bytes;
        t.s.free_bytes = nvfp4.free_bytes + 1024 * MiB;
        check(t.poll(27) == full - 512, "returning pressure interrupts an idle interval");
        t.s.live_slots = full;
        check(t.poll(39) == full && t.controller.ceiling(full) == full, "wake repays pressure debt");
    }
    {
        // Stale restoring_ state is cleared on subsequent evaluate() if a caller skips resized().
        Test t;
        t.poll(0);
        t.s.external_bytes += 768 * MiB;
        check(t.poll(1) == full - 512, "shrink under external pressure");
        t.apply(full - 512);
        t.s.external_bytes = nvfp4.external_bytes;
        t.s.free_bytes = nvfp4.free_bytes + 1024 * MiB;
        check(t.poll(2) == full - 512 && t.poll(14) == full && t.controller.restoring(),
              "idle clear interval marks restoring");
        // Skip t.apply(...) and re-introduce external pressure: next evaluate() must clear restoring().
        t.s.external_bytes += 768 * MiB;
        t.s.free_bytes = 200 * MiB;
        check(t.poll(15) < full - 512 && !t.controller.restoring() && t.controller.ceiling(full) == full - 512,
              "returning pressure clears unapplied restoring state");
    }
    std::printf("vram_pressure_test: %d checks, %d failures\n", checks, failures);
    return failures != 0;
}

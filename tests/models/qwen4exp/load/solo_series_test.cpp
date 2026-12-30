// tests/models/qwen4exp/load/solo_series_test.cpp - solo DFlash-2 series sizing and DraftCost convergence (CPU only).
#include "basalt/models/qwen4exp/decode/series.hpp"
#include "models/qwen4exp/load/window_rows.hpp"
#include "program/serve/batch_plan.hpp"

#include <cstdio>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

}  // namespace

int main() {
    using basalt::models::qwen4exp::generate::dflash2_solo_series_cap;
    using basalt::models::qwen4exp::generate::solo_series_window_rows;
    namespace series = basalt::models::qwen4exp::series;

    constexpr int64_t MiB = 1ll << 20;
    constexpr int64_t GiB = 1ll << 30;
    // Realistic Qwen4-35B-A3B arena slope: ~3.5 MiB per extra verify row.
    const auto wb = [](int rows) -> int64_t {
        return 40 * MiB + (int64_t) rows * (3584ll << 10);
    };

    // Cap calculation: K=8 -> 32 rows; K=10 -> 24 rows (kDmCap=256 -> 25 -> 24).
    check(dflash2_solo_series_cap(true, true, 1, 8, 8, true, false) == 32,
          "solo DFlash-2 series cap for K=8 is 32 rows");
    check(dflash2_solo_series_cap(true, true, 0, 8, 8, true, false) == 32,
          "solo (batch=0) DFlash-2 series cap for K=8 is 32 rows");
    check(dflash2_solo_series_cap(true, true, 1, 8, 10, true, false) == 24,
          "solo DFlash-2 series cap for K=10 is 24 rows");
    check(dflash2_solo_series_cap(true, true, 2, 8, 8, true, false) == 0,
          "multi-slot batch>1 does not use solo series cap");
    check(dflash2_solo_series_cap(true, false, 1, 8, 8, true, false) == 0,
          "multi-GPU does not use solo series cap");
    check(dflash2_solo_series_cap(true, true, 1, 8, 8, false, false) == 0,
          "disabled suffix drafter keeps solo series cap at 0");
    check(dflash2_solo_series_cap(true, true, 1, 8, 8, true, true) == 0,
          "streamed/disk KV keeps solo series cap at 0");
    check(dflash2_solo_series_cap(true, true, 1, 16, 8, true, false) == 0,
          "explicit wide spec != 8 keeps solo series cap at 0");

    // 24 GiB RTX PRO 4000 (~17 GiB avail for cache -> 1/64 = ~272 MiB budget vs ~84 MiB for 32 rows).
    {
        const int r8 = solo_series_window_rows(true, true, 1, 8, 8, true, true, false, 17 * GiB, 8, wb);
        check(r8 == 32 && series::rows(r8, 8) == 32,
              "24 GiB Qwen4-35B-A3B unlocks 32-row solo series within 1/64 cache budget");
        const int r10 = solo_series_window_rows(true, true, 1, 8, 10, true, true, false, 17 * GiB, 8, wb);
        check(r10 == 24 && series::rows(r10, 8) == 24,
              "24 GiB K=10 model unlocks 24-row solo series within 1/64 cache budget");
    }

    // Tight VRAM card (~2.4 GiB avail -> 1/64 = ~37 MiB: 16 rows (+28 MiB) fits, 24 (+56 MiB) does not).
    {
        const int r = solo_series_window_rows(true, true, 1, 8, 8, true, true, false, 2400 * MiB, 8, wb);
        check(r == 16 && series::rows(r, 8) == 16,
              "tight VRAM steps solo series down to 16 rows without displacing cache");
    }

    // Very tiny VRAM card (~1 GiB avail -> 1/64 = 16 MiB: stays at 8 rows).
    {
        const int r = solo_series_window_rows(true, true, 1, 8, 8, true, true, false, 1024 * MiB, 8, wb);
        check(r == 8 && series::rows(r, 8) == 0,
              "tiny VRAM keeps solo window at 8 rows");
    }

    // Non-DFlash2 or already-wide current_rows remain untouched.
    check(solo_series_window_rows(true, true, 1, 8, 8, false, true, false, 17 * GiB, 8, wb) == 8,
          "non-DFlash2 start stays at current_rows");
    check(solo_series_window_rows(true, true, 1, 8, 8, true, true, false, 17 * GiB, 16, wb) == 16,
          "already-wide current_rows is left unchanged");

    // DraftCost fast convergence at kMinWindows = 16 and asymmetric C=2 row packing.
    {
        basalt::program::serve::DraftCost dc;
        dc.set_experts(256, 8);
        for (int i = 0; i < 15; ++i) {
            const int r = 2 + (i % 7) * 2;
            dc.observe(r, 6.0 + 0.15 * r + 0.03 * dc.uniq(r));
        }
        check(!dc.ready(), "DraftCost stays calibrating at 15 observed windows");
        dc.observe(16, 6.0 + 0.15 * 16 + 0.03 * dc.uniq(16));
        check(dc.ready(), "DraftCost converges at 16 observed windows (kMinWindows=16)");
        dc.observe_draft(1.2);

        const std::vector<std::vector<double>> c2_asym = {
            {0.96, 0.94, 0.92, 0.90, 0.88, 0.85, 0.82},
            {0.15, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01},
        };
        const std::vector<int> shares = dc.shares(c2_asym, 8, 16);
        check(shares.size() == 2 && shares[0] > shares[1] && shares[0] >= 6 && shares[1] <= 2,
              "DraftCost allocates wider draft window to high-acceptance slot in C=2");
    }

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}

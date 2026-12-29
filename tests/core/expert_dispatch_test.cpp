// tests/core/expert_dispatch_test.cpp - the verify window dispatch's exit hygiene: the expert -> job map comes
// back empty after every window, an early return included, and the device-planned branch tolerates a missing
// residency table.  CPU only: a none-layout, a source whose blobs are missing, and both windows fail before
// the pool is reached.
#include "basalt/models/qwen4exp/decode/expert_dispatch.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <vector>

namespace {
int fail(const char* what) {
    std::fprintf(stderr, "FAIL %s\n", what);
    return 1;
}

// Every blob is missing except (0, 3): the first window builds one job before its out-of-range id fails it,
// the second fails at the first job.  Neither window reaches the pool.
struct MissingSource : basalt::core::ExpertSource {
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        static const uint8_t held[16] = {};
        return (layer == 0 && expert == 3) ? held : nullptr;
    }
};

// Two GPU hits, one PCIe alias, one RAM blob and two file misses. The first file miss fails
// after publishing the plan, so the exact group boundaries and read-ahead order are observable on CPU.
struct RoutedSource : MissingSource {
    uint8_t alias[16]{};
    mutable std::vector<int32_t> advised;
    const uint8_t* blob(int64_t layer, int64_t expert) override {
        return expert == 4 ? alias : MissingSource::blob(layer, expert);
    }
    bool file_extent(int64_t, int64_t expert, int& fd, uint64_t& off) const override {
        fd = 9; off = (uint64_t) expert * 4096;
        return expert == 1 || expert == 2 || expert == 5 || expert == 6;
    }
    void advise_cpu(int64_t, const int32_t* ids, int64_t n) const override { advised.insert(advised.end(), ids, ids + n); }
    bool pinned(int64_t, int64_t expert) const override { return expert == 4; }
    bool pcie_layer(int64_t) const override { return true; }
    const uint8_t* device_alias(int64_t, int64_t expert) const override { return expert == 4 ? alias : nullptr; }
};

bool job_of_clean(const basalt::core::ExpertDispatch& d) {
    return d.job_of.size() == (size_t) d.n_expert &&
           std::all_of(d.job_of.begin(), d.job_of.end(), [](int16_t j) { return j == -1; });
}
}  // namespace

int main() {
    using basalt::core::ExpertDispatch;
    constexpr int64_t kNE = 8, kLayers = 2;
    basalt::kernels::cpu::expert_layout_none(kLayers);
    std::vector<float> x(8, 0.5f), out(8, 0.0f);
    MissingSource src;

    // window 1: a valid id whose job is built, then an out-of-range one - the window fails mid-build.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        const int32_t ids[2] = {3, 99};
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 2, 1, out.data());
        if (!d.failed || d.fail_layer != 0 || d.fail_expert != 99) return fail("the out-of-range id");
        if (!job_of_clean(d)) return fail("job_of after the early return");
    }

    // window 2, same object with the failure cleared: a device plan and no residency table.
    {
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 1;
        d.src = &src;
        std::vector<int32_t> counts(4), start(3), dst(2), tok(2), start2(2);
        std::vector<unsigned long long> ptr(2), ptr2(2);
        basalt::core::GpuPlanSink sink;
        sink.counts = counts.data();
        sink.start = start.data();
        sink.dst = dst.data();
        sink.tok = tok.data();
        sink.ptr = ptr.data();
        sink.ptr2 = ptr2.data();
        sink.start2 = start2.data();
        sink.staging_cap = 0;
        sink.cap = 2;
        d.plan = &sink;
        const int32_t ids[1] = {5};
        d.usage.resize(kLayers * kNE);
        if (d.usage_weight != 1.0f) return fail("ordinary routing weight");
        d.usage_weight = 0.5f;
        basalt::core::expert_pool_dispatch_multi(d, x.data(), ids, 1, 1, out.data());
        if (d.usage[kNE + 5] != 0.5f) return fail("one weighted route at its layer and expert");
        if (!d.failed || d.fail_layer != 1 || d.fail_expert != 5) return fail("the missing blob under a plan");
        if (!job_of_clean(d)) return fail("job_of after the second early return");
    }

    // window 3: the widest window the verifier holds (every row of it, 10 routed experts a row) is inside the dispatch's tables:
    // it gets as far as the first missing blob, and one row more is refused for the tables.
    {
        constexpr int64_t kRows = basalt::kernels::kVerifyMaxT, kK = 10;
        const int64_t H = std::max<int64_t>(1, (int64_t) basalt::kernels::cpu::expert_layout().fmt[0].n_embd);
        std::vector<float> xw((size_t) ((kRows + 1) * H), 0.5f);
        std::vector<float> ow((size_t) ((kRows + 1) * kK * H), 0.0f);
        std::vector<int32_t> ids((size_t) ((kRows + 1) * kK), 5);
        ExpertDispatch d;
        d.n_expert = kNE;
        d.layers = 0;
        d.src = &src;
        basalt::core::expert_pool_dispatch_multi(d, xw.data(), ids.data(), kRows, kK, ow.data());
        if (!d.failed || d.fail_expert != 5) return fail("the widest window reaches the dispatch");
        if (!job_of_clean(d)) return fail("job_of after the widest window");
        ExpertDispatch d2;
        d2.n_expert = kNE;
        d2.layers = 0;
        d2.src = &src;
        basalt::core::expert_pool_dispatch_multi(d2, xw.data(), ids.data(), kRows + 1, kK, ow.data());
        if (!d2.failed || d2.fail_expert == 5) return fail("one row past the tables is refused");
    }

    for (int rows : {1, 2, 8, 9, 17, 32, 256}) {
        constexpr int k = 6;
        const int entries = k * rows;
        std::vector<int32_t> ids;
        for (int r = 0; r < rows; ++r) {
            const int32_t order[k] = {5, 2, 1, 4, 3, 6};
            for (int j = 0; j < k; ++j) ids.push_back(order[(j + r) % k]);
        }
        RoutedSource source;
        ExpertDispatch d;
        d.n_expert = kNE; d.layers = 0; d.src = &source; d.pcie_num = 256;
        const int32_t res[kNE] = {-1, 1, 0, -1, -1, -1, -1, -1};
        uint8_t cache[32]{};
        d.host_res = res; d.cache_base = cache; d.cache_blob = 16;
        std::vector<int32_t> start(entries + 1), start2(entries + 1), dst(entries), tok(entries);
        std::vector<unsigned long long> ptr(entries), ptr2(entries);
        int32_t counts[3]{};
        basalt::core::GpuPlanSink sink;
        sink.counts = counts; sink.start = start.data(); sink.start2 = start2.data();
        sink.dst = dst.data(); sink.tok = tok.data(); sink.ptr = ptr.data(); sink.ptr2 = ptr2.data();
        sink.cap = entries; sink.staging_cap = 64;
        d.plan = &sink;
        std::vector<float> inp(rows), output(entries);
        basalt::core::expert_pool_dispatch_multi(d, inp.data(), ids.data(), rows, k, output.data());
        if (!d.failed || d.fail_expert != 5 || !job_of_clean(d)) return fail("route scratch released before CPU dispatch");
        if (source.advised != std::vector<int32_t>{5, 6}) return fail("only distinct file misses enter the advice queue");
        const int parts = (rows + 7) / 8;
        if (counts[0] != 2 * parts || counts[1] != 3 * rows || counts[2] != parts)
            return fail("VRAM and bus group sizes");
        int entry = 0, group = 0;
        for (int expert : {2, 1, 4}) {
            if (expert == 4) group = 0;
            int seen = 0;
            for (int j = 0; j < entries; ++j) if (ids[j] == expert) {
                if (seen++ % 8 == 0) {
                    const auto* expected = expert == 4 ? source.alias : cache + 16 * res[expert];
                    if ((expert == 4 ? start2 : start)[group] != entry ||
                        (expert == 4 ? ptr2 : ptr)[group++] != (uintptr_t) expected) return fail("group start and alias");
                }
                if (dst[entry] != j || tok[entry] != j / k) return fail("stable row order within an expert");
                ++entry;
            }
        }
        if (start[2 * parts] != 2 * rows || start2[parts] != 3 * rows) return fail("group end offsets");
    }

    std::puts("expert dispatch: job_of is empty after every exit, a plan without a residency table is a miss, and the tables hold the widest window");
    return 0;
}

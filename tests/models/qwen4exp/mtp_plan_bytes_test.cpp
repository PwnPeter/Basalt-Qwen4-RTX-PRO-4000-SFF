// tests/models/qwen4exp/mtp_plan_bytes_test.cpp - what the draft layer's load() allocates from VRAM (the expert
// cache sizing reserves it): the pack's dense section plus the routed experts' Q2_0 blobs.  Host only.
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/mtp_scratch.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using namespace basalt::core::mtp_detail;
    for (int rows = 1; rows <= 64; ++rows) {
        for (int heads : {16, 24, 32}) {
            PassRecord r{rows, heads};
            check(r.steps() == rows && r.positions() == 5 * rows && r.words() == rows * (5 + heads),
                  "one packed transfer contains every token, step and position");
        }
    }
    for (int width : {2048, 2560}) {
        const size_t stride = (size_t) width * 4;
        const size_t bytes = 9 * stride * sizeof(float);
        for (auto base : {uintptr_t(0), UINTPTR_MAX - bytes - 1}) {
            check(overlap(base, base, bytes), "the identical range needs no copy");
            check(overlap(base, base + bytes - 1, bytes) && overlap(base + 1, base, bytes), "overlap in both directions");
            check(!overlap(base, base + bytes, bytes) && !overlap(base + bytes + 1, base, bytes), "adjacent or disjoint");
        }
        std::vector<float> rows(32 * stride), packed(28 * stride);
        for (size_t j = 0; j < rows.size(); ++j) rows[j] = (float) j;
        struct Slot { const float* R_rows; int T; };
        const Slot slots[] = {{rows.data() + 21 * stride, 11}, {rows.data(), 16}, {rows.data() + 17 * stride, 1}};
        int next = 0;
        hidden_chunks(slots, 3, stride, [&](const float* src, int first, int count) {
            check(first == next && count > 0 && count <= 8, "one ordered RMS tile");
            std::copy_n(src, count * stride, packed.data() + first * stride);
            next += count;
        });
        check(next == 28, "every hidden row visited once");
        size_t pos = 0;
        for (const Slot& slot : slots) {
            check(std::equal(slot.R_rows, slot.R_rows + slot.T * stride, packed.data() + pos), "scattered slot order");
            pos += slot.T * stride;
        }
    }
    using basalt::kernels::native_q8_1_bytes;
    for (int t : {1, 2, 3, 4, 8}) {
        const int hidden = std::min(8, t * 4);
        for (int width : {2048, 2560}) {
            const int attention = width == 2048 ? 4096 : 6144;
            const auto bytes = draft_q8_bytes(width, attention, 4, t);
            check(bytes >= native_q8_1_bytes(width, hidden), "the hidden input chunk fits");
            check(bytes >= native_q8_1_bytes(attention, t), "the attention rows fit");
            if (t >= 4) check(bytes == native_q8_1_bytes(attention, t), "a wide enough window needs no extra bytes");
        }
    }

    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_mtp_plan_bytes_test";
    std::filesystem::create_directories(dir);
    const basalt::core::ModelGeometry g{};
    basalt::core::ModelGeometry gg = g;
    gg.n_expert = 4;
    gg.n_embd = 2048;
    gg.n_ff = 512;
    const uint64_t blob = basalt::kernels::cpu::q2_blob_bytes(gg.n_embd, gg.n_ff);
    check(blob > 0, "the Q2_0 blob size at the draft layer's widths");
    const uint64_t n = 8192;
    const auto dense = dir / "dense";
    const auto index = dir / "index";
    const auto experts = dir / "experts";
    {
        std::ofstream f(dense, std::ios::binary);
        const std::string pad((size_t) n, 'x');
        f.write(pad.data(), (std::streamsize) n);
    }
    {
        std::ofstream f(index);
        f << "fc_hidden.weight bf16 16 256 0 " << n << "\n";
    }
    {
        std::ofstream f(experts, std::ios::binary);
        const std::string pad((size_t) (4 * blob), 'y');
        f.write(pad.data(), (std::streamsize) (4 * blob));
    }
    basalt::core::MtpFiles files;
    files.dense = basalt::core::FileRange(dense.string(), 0, n);
    files.index = basalt::core::FileRange(index.string(), 0, 0);
    files.experts = basalt::core::FileRange(experts.string(), 0, 0);
    uint64_t out = 0;
    std::string err;
    check(basalt::core::MtpDrafter::plan_bytes(files, gg, out, err), "plan_bytes computed");
    check(out == n + 4 * blob, "plan_bytes = the dense section + the experts' blobs");
    const basalt::core::ModelGeometry d = basalt::core::MtpDrafter::draft_geometry(files, gg);
    check(d.n_expert == 4, "draft_geometry counts the experts file's blobs");
    std::printf("mtp_plan_bytes_test: %d checks ok (dense %llu + 4 x %llu = %llu bytes)\n", checks,
                (unsigned long long) n, (unsigned long long) blob, (unsigned long long) out);
    return 0;
}

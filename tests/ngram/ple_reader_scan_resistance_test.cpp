// tests/ngram/ple_reader_scan_resistance_test.cpp - verifies that PleReader's scan-resistant 8-way segmented
// RowCache preserves multi-hit decode-hot PLE rows across long 1-touch bulk prefill scans while still promoting
// genuinely warm rows and returning exact byte-for-byte data.
#include "basalt/ngram/ple_reader.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr uint64_t kHeader = 128;
constexpr uint32_t kRowBytes = 96;
constexpr uint32_t kTotalRows = 1200;

void expected_row(uint32_t row, uint8_t* out) {
    for (uint32_t i = 0; i < kRowBytes; ++i) out[i] = (uint8_t) ((row * 37u + i * 13u + 7u) & 0xffu);
    std::memcpy(out, &row, sizeof(row));
}

bool read_and_verify(basalt::ngram::PleReader& rd, const std::vector<uint32_t>& rows, const char* label) {
    std::vector<uint8_t> out(rows.size() * kRowBytes, 0xCC);
    std::string err;
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) {
        std::fprintf(stderr, "%s: collect failed: %s\n", label, err.c_str());
        return false;
    }
    uint8_t want[kRowBytes];
    for (size_t i = 0; i < rows.size(); ++i) {
        expected_row(rows[i], want);
        if (std::memcmp(want, out.data() + i * kRowBytes, kRowBytes) != 0) {
            std::fprintf(stderr, "%s: row %u mismatch\n", label, rows[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path path = fs::temp_directory_path() / "basalt_ple_scan_resistance_test.bin";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> hdr(kHeader, 0x5A);
        f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
        uint8_t row[kRowBytes];
        for (uint32_t r = 0; r < kTotalRows; ++r) {
            expected_row(r, row);
            f.write(reinterpret_cast<const char*>(row), (std::streamsize) sizeof(row));
        }
        check((bool) f, "ple_scan_resistance: created temporary PLE table");
    }
    struct Guard {
        fs::path p;
        ~Guard() {
            std::error_code ec;
            fs::remove(p, ec);
        }
    } guard{path};

    basalt::ngram::PleReader rd;
    std::string err;
    // Tiny 64-row cache (8 sets x 8 ways: 5 protected + 3 probation ways per set).
    check(rd.open(path.string(), kHeader, kTotalRows, 64, 64, err, kRowBytes),
          "ple_scan_resistance: opened PleReader in direct mode with 64-row cache");

    // 1. Warm 16 decode-hot rows with 2 accesses each so they promote into protected ways [0, 5).
    std::vector<uint32_t> hot;
    for (uint32_t r = 0; r < 16; ++r) hot.push_back(r);
    check(read_and_verify(rd, hot, "warm pass 1"), "ple_scan_resistance: hot rows pass 1 exact");
    check(read_and_verify(rd, hot, "warm pass 2"), "ple_scan_resistance: hot rows pass 2 exact");

    // 2. Run a 480-row single-touch bulk prefill scan (7.5x the entire cache capacity!).
    //    Naive 8-way LRU would flush 100% of the 16 hot rows; scan-resistant cache retains them.
    std::vector<uint32_t> bulk;
    for (uint32_t r = 100; r < 580; ++r) bulk.push_back(r);
    check(read_and_verify(rd, bulk, "bulk prefill scan"), "ple_scan_resistance: 480-row bulk scan exact");

    // 3. Re-query the 16 decode-hot rows and verify strong retention in cache!
    rd.reset_stats();
    check(read_and_verify(rd, hot, "post-scan hot re-query"), "ple_scan_resistance: hot rows after bulk scan exact");
    const auto st_hot = rd.snapshot();
    std::printf("  post-scan hot cache hits: %llu / %llu\n", (unsigned long long) st_hot.cache_hits,
                (unsigned long long) st_hot.requests);
    check(st_hot.cache_hits >= 12, "ple_scan_resistance: >= 75% of decode-hot rows survive 7.5x bulk prefill scan");

    // 4. Verify a brand-new row touched twice promotes out of probation and survives a second bulk scan.
    const std::vector<uint32_t> newcomer = {600, 601, 602, 603};
    check(read_and_verify(rd, newcomer, "newcomer pass 1"), "ple_scan_resistance: newcomer pass 1 exact");
    check(read_and_verify(rd, newcomer, "newcomer pass 2"), "ple_scan_resistance: newcomer pass 2 exact");
    std::vector<uint32_t> bulk2;
    for (uint32_t r = 640; r < 1120; ++r) bulk2.push_back(r);
    check(read_and_verify(rd, bulk2, "second bulk scan"), "ple_scan_resistance: second distinct bulk scan exact");
    rd.reset_stats();
    check(read_and_verify(rd, newcomer, "newcomer after scan"), "ple_scan_resistance: newcomer after scan exact");
    const auto st_new = rd.snapshot();
    std::printf("  post-scan newcomer cache hits: %llu / %llu\n", (unsigned long long) st_new.cache_hits,
                (unsigned long long) st_new.requests);
    check(st_new.cache_hits >= 3, "ple_scan_resistance: promoted newcomers survive subsequent bulk scan");

    rd.close();
    std::printf(g_fail ? "%d FAILED\n" : "all passed\n", g_fail);
    return g_fail ? 1 : 0;
}

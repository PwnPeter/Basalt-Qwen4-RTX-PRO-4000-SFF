// tests/ngram/ple_reader_slru_test.cpp - 8-way SLRU scan resistance for PleReader::RowCache (CPU only).
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

constexpr uint64_t kHeader = 192;
constexpr uint32_t kRowBytes = 90;

void expected_row(uint32_t row, uint8_t* out) {
    for (uint32_t b = 0; b < kRowBytes; ++b) out[b] = static_cast<uint8_t>((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

bool make_table(const std::string& path, uint32_t rows) {
    std::ofstream f(path, std::ios::binary);
    std::vector<uint8_t> head(kHeader, 0xAB);
    f.write(reinterpret_cast<const char*>(head.data()), (std::streamsize) head.size());
    std::vector<uint8_t> r(kRowBytes);
    for (uint32_t i = 0; i < rows; ++i) {
        expected_row(i, r.data());
        f.write(reinterpret_cast<const char*>(r.data()), (std::streamsize) kRowBytes);
    }
    return (bool) f;
}

size_t row_set(uint32_t row, uint64_t sets) {
    const uint64_t x = row * 0x9E3779B97F4A7C15ull;
    return (size_t) ((x ^ (x >> 29)) % sets);
}

bool read_and_verify(basalt::ngram::PleReader& rd, const std::vector<uint32_t>& rows, std::string& err) {
    std::vector<uint8_t> out(rows.size() * kRowBytes, 0xCC);
    const auto t = rd.issue(rows.data(), rows.size(), out.data());
    if (!rd.collect(t, err)) return false;
    std::vector<uint8_t> want(kRowBytes);
    for (size_t i = 0; i < rows.size(); ++i) {
        expected_row(rows[i], want.data());
        if (std::memcmp(want.data(), out.data() + i * kRowBytes, kRowBytes) != 0) return false;
    }
    return true;
}

}  // namespace

int main() {
    namespace ng = basalt::ngram;
    const uint32_t n_rows = 4096;
    const uint64_t cache_rows = 64;   // 8 sets x 8 ways (5 protected + 3 probationary per set)
    const uint64_t sets = cache_rows / 8;

    const std::string path = basalt::platform::temp_dir() + "/basalt_ple_slru_test_" +
                             std::to_string(basalt::platform::process_id()) + ".bin";
    check(make_table(path, n_rows), "create synthetic PLE table");

    ng::PleReader rd;
    std::string err;
    check(rd.open(path, kHeader, n_rows, 8, cache_rows, err, kRowBytes), "open PleReader with 64-row SLRU cache");

    // Pick 5 hot rows that all map to set 0 (filling all 5 protected ways of set 0) and 64 cold rows that ALSO
    // map to set 0 (simulating a heavy single-touch 16K/64K prefill scan colliding directly with set 0).
    std::vector<uint32_t> hot, cold;
    for (uint32_t r = 0; r < n_rows && (hot.size() < 5 || cold.size() < 64); ++r) {
        if (row_set(r, sets) != 0) continue;
        if (hot.size() < 5) hot.push_back(r);
        else cold.push_back(r);
    }
    check(hot.size() == 5 && cold.size() == 64, "found 5 hot + 64 colliding cold rows in set 0");

    // Pass 1: cold insert of the 5 hot rows into probationary segment.
    check(read_and_verify(rd, hot, err), "initial read of 5 hot rows");
    // Pass 2: second access promotes all 5 hot rows into the protected segment (kHotBit set).
    rd.reset_stats();
    check(read_and_verify(rd, hot, err), "second read promotes all 5 hot rows to protected");
    check(rd.stats().reads == 0 && rd.stats().cache_hits == 5, "promotion pass served 100% from cache");

    // Sweep 64 distinct colliding single-touch cold rows through set 0 (8x the set's total ways!).
    // Under plain 8-way LRU all 5 hot rows would be evicted; under 8-way SLRU all 5 MUST survive untouched.
    check(read_and_verify(rd, cold, err), "single-touch colliding scan of 64 cold rows succeeds");

    rd.reset_stats();
    check(read_and_verify(rd, hot, err), "hot rows read back cleanly after 64-row colliding scan");
    check(rd.stats().reads == 0 && rd.stats().cache_hits == 5,
          "SLRU scan resistance: all 5 protected hot rows survived 64 colliding cold insertions with 0 disk reads");

    // Verify probationary promotion works: touch a 6th row twice -> promotes to protected and demotes LRU hot row.
    const std::vector<uint32_t> sixth = {cold[0]};
    check(read_and_verify(rd, sixth, err), "insert 6th row into probationary");
    rd.reset_stats();
    check(read_and_verify(rd, sixth, err), "second access promotes 6th row to protected");
    check(rd.stats().reads == 0 && rd.stats().cache_hits == 1, "6th row hit in probationary before promotion");

    // Another cold sweep should preserve the newly promoted 6th row.
    const std::vector<uint32_t> cold2(cold.begin() + 1, cold.begin() + 33);
    check(read_and_verify(rd, cold2, err), "second colliding cold sweep");
    rd.reset_stats();
    check(read_and_verify(rd, sixth, err), "newly promoted 6th row survives subsequent cold sweep");
    check(rd.stats().reads == 0 && rd.stats().cache_hits == 1, "promoted 6th row remains cached with 0 disk reads");
    check(rd.cache_size() <= rd.cache_capacity(), "cache size stays within capacity bound");

    rd.close();
    (void) basalt::platform::remove_file(path);

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}

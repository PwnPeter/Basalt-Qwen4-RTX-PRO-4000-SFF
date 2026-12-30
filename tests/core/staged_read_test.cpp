// tests/core/staged_read_test.cpp - zero-copy O_DIRECT staged reads and DirectFdCache identity handling (CPU only).
#include "basalt/core/staged_read.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<uint8_t>((i * 131u + seed * 37u + (i >> 8)) & 0xffu);
    return out;
}

bool write_file_bytes(const std::string& path, const std::vector<uint8_t>& data) {
    const int fd = basalt::platform::open_write_utf8(path);
    if (fd < 0) return false;
    const bool ok = basalt::platform::pwrite_all(fd, data.data(), (uint64_t) data.size(), 0) &&
                    basalt::platform::sync_fd(fd);
    basalt::platform::close_fd(fd);
    return ok;
}

}  // namespace

int main() {
    using basalt::core::DirectFdCache;
    using basalt::core::kStageAlign;
    using basalt::core::read_staged_unbuffered;
    using basalt::core::round_up_align;
    using basalt::core::staged_buffer_bytes;

    check(round_up_align(0) == 0 && round_up_align(1) == kStageAlign && round_up_align(kStageAlign) == kStageAlign &&
              round_up_align(kStageAlign + 1) == 2 * kStageAlign,
          "round_up_align aligns byte counts to 4096");
    check(staged_buffer_bytes(1) == 3 * kStageAlign && staged_buffer_bytes(3145728) == 3145728 + 2 * kStageAlign,
          "staged_buffer_bytes reserves headroom for unaligned start and end");

    const std::string dir = basalt::platform::temp_dir();
    const std::string path = dir + "/basalt_staged_read_test_" + std::to_string(basalt::platform::process_id()) + ".bin";
    const size_t file_len = 256 * 1024 + 777;   // non-page-multiple tail to exercise EOF tail reads
    const std::vector<uint8_t> data = make_pattern(file_len, 0x19);
    check(write_file_bytes(path, data), "create synthetic fixture file");

    const int bfd = basalt::platform::open_fd_utf8(path);
    check(bfd >= 0, "open fixture file descriptor");

    DirectFdCache cache;
    const int dfd = cache.get(bfd);
    check(cache.get(bfd) == dfd, "DirectFdCache returns the same descriptor on repeated lookups");

    const size_t max_read = 140 * 1024;
    const size_t buf_cap = staged_buffer_bytes(max_read);
    uint8_t* aligned = static_cast<uint8_t*>(basalt::platform::alloc_aligned(buf_cap, kStageAlign));
    check(aligned != nullptr && (reinterpret_cast<uintptr_t>(aligned) & (kStageAlign - 1)) == 0,
          "allocate 4096-aligned staging buffer");

    struct Case {
        uint64_t off;
        size_t len;
        const char* label;
    };
    const Case cases[] = {
        {0, 1, "single byte at offset 0"},
        {0, 4096, "exact single aligned page"},
        {17, 513, "unaligned sub-page read"},
        {4095, 2, "2-byte straddle across page boundary"},
        {8193, 10000, "unaligned multi-page read"},
        {4096 * 7 + 333, 131072, "128 KiB unaligned blob read"},
        {file_len - 1024, 1024, "unaligned read ending at exact non-page EOF"},
        {file_len - 777, 777, "aligned start read ending at non-page EOF"},
        {file_len - 1, 1, "last byte of file"},
    };
    for (const Case& c : cases) {
        std::memset(aligned, 0xA5, buf_cap);
        bool used_direct = false;
        const uint8_t* ptr = read_staged_unbuffered(dfd, bfd, aligned, buf_cap, c.off, c.len, &used_direct);
        const bool bytes_ok = ptr != nullptr && std::memcmp(ptr, data.data() + c.off, c.len) == 0;
        const size_t expected_head = (size_t) (c.off & (kStageAlign - 1));
        const bool zero_copy_ok = !used_direct || ptr == aligned + expected_head;
        check(bytes_ok && zero_copy_ok, c.label);
    }

    // Unaligned buffer pointer must safely fall back to buffered pread_all with exact bytes.
    {
        bool used_direct = true;
        const uint8_t* ptr = read_staged_unbuffered(dfd, bfd, aligned + 3, buf_cap - 3, 4099, 5000, &used_direct);
        check(ptr == aligned + 3 && !used_direct && std::memcmp(ptr, data.data() + 4099, 5000) == 0,
              "unaligned buffer falls back cleanly to buffered pread");
    }

    // Missing direct_fd (-1) must fall back to buffered pread_all.
    {
        bool used_direct = true;
        const uint8_t* ptr = read_staged_unbuffered(-1, bfd, aligned, buf_cap, 12345, 7890, &used_direct);
        check(ptr == aligned && !used_direct && std::memcmp(ptr, data.data() + 12345, 7890) == 0,
              "direct_fd=-1 falls back cleanly to buffered pread");
    }

    // Reading past EOF must fail rather than returning partial garbage.
    {
        bool used_direct = false;
        const uint8_t* ptr = read_staged_unbuffered(dfd, bfd, aligned, buf_cap, file_len - 10, 64, &used_direct);
        check(ptr == nullptr, "read past EOF returns nullptr");
    }

    // File replacement: closing bfd and opening a new file with different content refreshes DirectFdCache.
    basalt::platform::close_fd(bfd);
    const std::string path2 = path + ".v2";
    const std::vector<uint8_t> data2 = make_pattern(file_len + 123, 0x77);
    check(write_file_bytes(path2, data2) && basalt::platform::rename_replace(path2, path),
          "replace fixture file with new inode/size");
    const int bfd2 = basalt::platform::open_fd_utf8(path);
    check(bfd2 >= 0, "reopen replaced fixture file");
    const int dfd2 = cache.get(bfd2);
    {
        bool used_direct = false;
        const uint8_t* ptr = read_staged_unbuffered(dfd2, bfd2, aligned, buf_cap, 4100, 8192, &used_direct);
        check(ptr != nullptr && std::memcmp(ptr, data2.data() + 4100, 8192) == 0,
              "DirectFdCache reads new file bytes after file replacement");
    }

    cache.clear();
    basalt::platform::close_fd(bfd2);
    basalt::platform::free_aligned(aligned);
    (void) basalt::platform::remove_file(path);

    std::printf("%s\n", g_fail ? "FAILED" : "all passed");
    return g_fail ? 1 : 0;
}

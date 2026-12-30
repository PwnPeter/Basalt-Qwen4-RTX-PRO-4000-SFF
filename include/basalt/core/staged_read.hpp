// include/basalt/core/staged_read.hpp - aligned zero-copy unbuffered (O_DIRECT) reads into staged host buffers.
#pragma once

#include "basalt/platform/file.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace basalt::core {

inline constexpr size_t kStageAlign = 4096;

inline constexpr size_t round_up_align(size_t n) {
    return (n + (kStageAlign - 1)) & ~(kStageAlign - 1);
}

/// Capacity (in bytes) required for an aligned staging buffer to hold an arbitrary unaligned file read of `blob_bytes`
/// via O_DIRECT without a bounce copy: up to `kStageAlign - 1` leading bytes + `blob_bytes` + trailing alignment pad.
inline constexpr size_t staged_buffer_bytes(size_t blob_bytes) {
    return round_up_align(blob_bytes) + 2 * kStageAlign;
}

// Read into a kStageAlign-aligned buffer with room for n + 2*kStageAlign. An unaligned extent
// starts inside the returned pages. The original buffered descriptor backs up the direct one.
// Returns null if both reads failed. The caller owns both descriptors and the storage.
const uint8_t* read_staged(int direct, int buffered, uint8_t* buf, uint64_t pos, uint64_t n,
                           std::atomic<uint64_t>* buffered_bytes = nullptr);

/// Caches unbuffered (`O_DIRECT`) file descriptors keyed by `(buffered_fd, file_identity)` so repeated reads across
/// prefill layers never pay per-layer open/close overhead and automatically refresh if a descriptor is recycled for a
/// different file instance.
class DirectFdCache {
public:
    DirectFdCache() = default;
    ~DirectFdCache() { clear(); }
    DirectFdCache(const DirectFdCache&) = delete;
    DirectFdCache& operator=(const DirectFdCache&) = delete;

    /// Returns a cached unbuffered descriptor for `buffered_fd`, or -1 when unbuffered I/O is unavailable.
    int get(int buffered_fd) {
        if (buffered_fd < 0) return -1;
        std::string id;
        if (!basalt::platform::file_identity(buffered_fd, id)) return -1;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = entries_.find(buffered_fd);
        if (it != entries_.end() && it->second.identity == id) return it->second.direct_fd;
        if (it != entries_.end() && it->second.direct_fd >= 0) {
            basalt::platform::close_fd(it->second.direct_fd);
            it->second.direct_fd = -1;
        }
        const int dfd = basalt::platform::open_unbuffered(buffered_fd);
        entries_[buffered_fd] = Entry{std::move(id), dfd};
        return dfd;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : entries_)
            if (kv.second.direct_fd >= 0) basalt::platform::close_fd(kv.second.direct_fd);
        entries_.clear();
    }

private:
    struct Entry {
        std::string identity;
        int direct_fd = -1;
    };
    std::mutex mu_;
    std::unordered_map<int, Entry> entries_;
};

/// Reads `bytes` from file offset `off` into `aligned_buf` (capacity `buf_cap`) without a bounce copy:
/// - When `direct_fd >= 0`, `aligned_buf` is `kStageAlign`-aligned, and `buf_cap >= round_up_align(head + bytes)`,
///   issues an aligned `pread` through `direct_fd` and returns `aligned_buf + head` directly.
/// - Otherwise (or if the unbuffered read fails/truncates short of `head + bytes`), falls back to buffered `pread_all`
///   through `buffered_fd` into `aligned_buf` and returns `aligned_buf`.
/// Returns `nullptr` if both paths fail.
inline const uint8_t* read_staged_unbuffered(int direct_fd, int buffered_fd, uint8_t* aligned_buf, size_t buf_cap,
                                             uint64_t off, size_t bytes, bool* used_direct = nullptr) {
    if (used_direct != nullptr) *used_direct = false;
    if (aligned_buf == nullptr) return nullptr;
    if (bytes == 0) return aligned_buf;
    const uint64_t aligned_off = off & ~uint64_t{kStageAlign - 1};
    const size_t head = (size_t) (off - aligned_off);
    const size_t want_end = head + bytes;
    const size_t aligned_len = round_up_align(want_end);
    const bool aligned_ptr = (reinterpret_cast<uintptr_t>(aligned_buf) & (kStageAlign - 1)) == 0;
    if (direct_fd >= 0 && aligned_ptr && aligned_len <= buf_cap) {
        size_t done = 0;
        bool ok = true;
        while (done < aligned_len) {
            const int64_t n = basalt::platform::pread(direct_fd, aligned_buf + done, aligned_len - done, aligned_off + done);
            if (n < 0) {
                ok = false;
                break;
            }
            if (n == 0) break;   // EOF at end of file: valid as long as we read at least `want_end` bytes
            done += (size_t) n;
        }
        if (ok && done >= want_end) {
            if (used_direct != nullptr) *used_direct = true;
            return aligned_buf + head;
        }
    }
    if (buffered_fd < 0 || bytes > buf_cap) return nullptr;
    if (!basalt::platform::pread_all(buffered_fd, aligned_buf, (uint64_t) bytes, off)) return nullptr;
    return aligned_buf;
}

}  // namespace basalt::core

// src/models/qwen4exp/prefill/direct_fd_cache.hpp - per-(fd, file_identity) cache of unbuffered descriptors.
//
// Each file-tier prefill layer reads hundreds of expert blobs from the same backing model file descriptor. Re-opening
// an O_DIRECT descriptor per layer (or per chunk) wastes syscalls, while caching solely by integer fd can return a
// stale handle if a descriptor is closed and reused for a different file. Binding each cached unbuffered descriptor
// to `(fd, file_identity(fd))` reuses the handle across all layers and prompts while detecting descriptor reuse.
#pragma once

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <string>
#include <vector>

namespace basalt::prefill::detail {

class DirectFdCache {
public:
    struct Entry {
        int fd = -1;
        std::string identity;
        int direct_fd = -1;
    };

    DirectFdCache() = default;
    ~DirectFdCache() { clear(); }
    DirectFdCache(const DirectFdCache&) = delete;
    DirectFdCache& operator=(const DirectFdCache&) = delete;

    /// Ensures an unbuffered descriptor is cached for `fd` (called on the coordinator thread before readers wake).
    /// Returns the cached unbuffered fd, or -1 if unbuffered I/O or file identity is unavailable for `fd`.
    int ensure(int fd) {
        if (fd < 0) return -1;
        std::string id;
        if (!basalt::platform::file_identity(fd, id)) id.clear();
        auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.fd == fd; });
        if (it != entries_.end() && !id.empty() && it->identity == id) return it->direct_fd;
        if (it == entries_.end()) {
            entries_.push_back(Entry{fd, {}, -1});
            it = entries_.end() - 1;
        } else if (it->direct_fd >= 0) {
            basalt::platform::close_fd(it->direct_fd);
            it->direct_fd = -1;
        }
        it->identity = id;
        if (id.empty()) return -1;   // descriptor whose file cannot be told apart from the next one is read cached
        it->direct_fd = basalt::platform::open_unbuffered(fd);
        return it->direct_fd;
    }

    /// Lock-free read-only lookup for reader threads (valid after `ensure` finishes on the coordinator thread).
    int find(int fd) const {
        for (const Entry& e : entries_)
            if (e.fd == fd) return e.direct_fd;
        return -1;
    }

    size_t size() const { return entries_.size(); }

    void clear() {
        for (Entry& e : entries_) {
            if (e.direct_fd >= 0) basalt::platform::close_fd(e.direct_fd);
            e.direct_fd = -1;
        }
        entries_.clear();
    }

private:
    std::vector<Entry> entries_;
};

}  // namespace basalt::prefill::detail

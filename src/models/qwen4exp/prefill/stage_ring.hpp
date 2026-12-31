#pragma once

#include "ssd_lookahead_policy.hpp"

#include <atomic>
#include <cstddef>

namespace basalt::prefill::detail {

// One ticket per DMA buffer. Even tickets let a worker wait on the previous DMA event and
// refill the buffer. Odd tickets publish its data to the issuer, which records the next event.
// Several workers may wait for different turns of a slow slot. Cancellation wakes them all.
class StageRing {
public:
    static constexpr int kMemDepth = basalt::prefill::kMemRingDepth;
    static constexpr int kFileDepth = basalt::prefill::kSsdFileRingDepth;
    static constexpr int depth = kFileDepth;
    static constexpr size_t buffers(size_t jobs, int active_depth = kMemDepth) {
        const size_t d = active_depth > 0 && active_depth < depth ? (size_t) active_depth : (size_t) depth;
        return jobs < d ? jobs : d;
    }
    int active_depth() const { return active_depth_; }
    void reset(int active_depth = depth) {
        active_depth_ = active_depth > 0 && active_depth < depth ? active_depth : depth;
        for (int i = 0; i < active_depth_; ++i) tickets_[i].store(0, std::memory_order_relaxed);
    }
    bool acquire(int job) const { return wait_for(job, 0); }
    bool try_acquire(int job) const {
        const int d = active_depth_;
        return tickets_[job % d].load(std::memory_order_acquire) == 2 * (job / d);
    }
    bool cancelled(int job) const {
        const int d = active_depth_;
        return tickets_[job % d].load(std::memory_order_acquire) < 0;
    }
    bool ready(int job) const { return wait_for(job, 1); }
    void publish(int job) { advance(job, 0); }
    void issued(int job) { advance(job, 1); }
    void cancel() {
        for (int i = 0; i < active_depth_; ++i) {
            tickets_[i].store(-1, std::memory_order_release);
            tickets_[i].notify_all();
        }
    }

private:
    int active_depth_ = depth;
    std::atomic<int> tickets_[depth]{};
    bool wait_for(int job, int phase) const {
        const int d = active_depth_;
        const auto& ticket = tickets_[job % d];
        const int expected = 2 * (job / d) + phase;
        for (;;) {
            const int v = ticket.load(std::memory_order_acquire);
            if (v == expected) return true;
            if (v < 0) return false;
            ticket.wait(v, std::memory_order_acquire);
        }
    }
    void advance(int job, int phase) {
        const int d = active_depth_;
        auto& ticket = tickets_[job % d];
        int before = 2 * (job / d) + phase;
        // An in-flight read completing after cancel must leave the cancellation visible.
        if (ticket.compare_exchange_strong(before, before + 1, std::memory_order_release)) ticket.notify_all();
    }
};

}  // namespace basalt::prefill::detail

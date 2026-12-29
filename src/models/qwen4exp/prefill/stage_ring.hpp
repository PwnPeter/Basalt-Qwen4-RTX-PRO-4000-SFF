#pragma once

#include <atomic>
#include <cstddef>

namespace basalt::prefill::detail {

// One ticket per DMA buffer. Even tickets let a worker wait on the previous DMA event and
// refill the buffer. Odd tickets publish its data to the issuer, which records the next event.
// Several workers may wait for different turns of a slow slot. Cancellation wakes them all.
class StageRing {
public:
    static constexpr int depth = 32;
    static constexpr size_t buffers(size_t jobs) { return jobs < depth ? jobs : depth; }
    void reset() {
        for (auto& ticket : tickets_) ticket.store(0, std::memory_order_relaxed);
    }
    bool acquire(int job) const { return wait_for(job, 0); }
    bool ready(int job) const { return wait_for(job, 1); }
    void publish(int job) { advance(job, 0); }
    void issued(int job) { advance(job, 1); }
    void cancel() {
        for (auto& ticket : tickets_) {
            ticket.store(-1, std::memory_order_release);
            ticket.notify_all();
        }
    }

private:
    std::atomic<int> tickets_[depth]{};
    bool wait_for(int job, int phase) const {
        const auto& ticket = tickets_[job % depth];
        const int expected = 2 * (job / depth) + phase;
        for (;;) {
            const int v = ticket.load(std::memory_order_acquire);
            if (v == expected) return true;
            if (v < 0) return false;
            ticket.wait(v, std::memory_order_acquire);
        }
    }
    void advance(int job, int phase) {
        auto& ticket = tickets_[job % depth];
        int before = 2 * (job / depth) + phase;
        // An in-flight read completing after cancel must leave the cancellation visible.
        if (ticket.compare_exchange_strong(before, before + 1, std::memory_order_release)) ticket.notify_all();
    }
};

}  // namespace basalt::prefill::detail

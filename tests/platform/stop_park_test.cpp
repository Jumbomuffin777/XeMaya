// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// stop_park_test: the stop's thread parking (strata/platform/stop_park.hpp, #4), host only, no GPU.  A driver thread
// parks the process as the engine's stop thread does: the main thread and the noted threads stop running, a thread
// that was not noted (the GPU runtime's, say) goes on, and a noted thread that has ended is not asked.  The driver ends
// the process with _exit, as the stop does.  Released, the parked threads run again.
#include "strata/platform/stop_park.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#if defined(__linux__)
#include <unistd.h>

namespace {
std::atomic<long> main_ticks{0};
std::atomic<long> noted_ticks[3];
std::atomic<long> other_ticks{0};
std::atomic<int> started{0};
int failures = 0;
#define CHECK(c)                                                                                                  \
    do {                                                                                                          \
        if (!(c)) {                                                                                               \
            std::fprintf(stderr, "FAILED %s:%d: %s\n", __FILE__, __LINE__, #c);                                   \
            ++failures;                                                                                           \
        }                                                                                                         \
    } while (0)

void settle() { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }

long sum_noted() { return noted_ticks[0].load() + noted_ticks[1].load() + noted_ticks[2].load(); }

void drive() {
    while (started.load() < 4) std::this_thread::yield();
    settle();
    const strata::platform::ParkResult r = strata::platform::park_engine_threads(std::chrono::milliseconds(500));
    // the main thread and the three noted ones; the ended one and the other thread are not asked
    CHECK(r.asked == 4);
    CHECK(r.parked == 4);
    settle();
    const long m = main_ticks.load(), n = sum_noted(), o = other_ticks.load();
    settle();
    CHECK(main_ticks.load() == m);
    CHECK(sum_noted() == n);
    CHECK(other_ticks.load() > o);   // not noted: never parked
    // released, the threads go on from where they were
    strata::platform::release_parked_threads();
    settle();
    CHECK(main_ticks.load() > m);
    CHECK(sum_noted() > n);
    std::fprintf(stderr, "stop_park_test: asked %d, parked %d: %s\n", r.asked, r.parked, failures ? "FAILED" : "ok");
    _exit(failures == 0 ? 0 : 1);
}
}  // namespace

int main() {
    if (!strata::platform::install_stop_park()) {
        std::fprintf(stderr, "stop_park_test: no real-time signal free for the park; skipped\n");
        return 77;
    }
    // a noted thread that has ended frees its entry before the park
    std::thread([] { strata::platform::note_parkable_thread(); }).join();
    for (int i = 0; i < 3; ++i)
        std::thread([i] {
            strata::platform::note_parkable_thread();
            strata::platform::note_parkable_thread();   // a second note takes no second entry
            started.fetch_add(1);
            for (;;) noted_ticks[i].fetch_add(1, std::memory_order_relaxed);
        }).detach();
    std::thread([] {
        started.fetch_add(1);
        for (;;) {
            other_ticks.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }).detach();
    std::thread(drive).detach();
    for (;;) main_ticks.fetch_add(1, std::memory_order_relaxed);
}
#else
int main() {
    std::fprintf(stderr, "stop_park_test: Linux only; skipped\n");
    return 77;
}
#endif

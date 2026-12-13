// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// strata/platform/stop_park.hpp - holds the engine's own threads still when SIGTERM or SIGINT ends it (issue #4).
//
// On a stop the engine drains the GPUs' queues and `_exit`s (src/program/generate.cpp, route_stop_signals).  On an Arc
// Pro B60 (xe) about 1 stop in 6 in the middle of a prompt still logged a copy-engine page fault (`Engine memory CAT
// error`, class=bcs), and the next engine's first copy could hang until a GT reset: the xe driver tears the process's
// VM down while the compute runtime's direct-submission rings on the copy engine still run (reported upstream as
// drm/xe work item 9963).  The drain alone did not close it, because the engine's threads go on queueing work while it
// runs.  So the stop thread first parks the engine's own threads here (nothing new is queued), then drains, then waits
// a moment so the runtime's idle controller stops the rings (XeMaya's code, after khayashi4337's analysis on #4).
//
// "The engine's own threads" are the main thread and the threads that called `note_parkable_thread()`: never a thread
// the GPU runtime created, even one that inherited a "strata-..." name from the thread that created it (the runtime's
// controller has to keep running for the rings to stop).  A thread that ends frees its entry.
//
// A parked thread can be released (`release_parked_threads`), and the stop does so when the drain does not end in
// time: some GPU kernels spin until a host thread raises a flag (`wait_flag_ge`, `doorbell_wait`: the CPU's share of a
// layer's experts), and a parked host thread would leave them spinning, so the drain would never end.  Released, the
// threads raise their flags and the drain ends as it did before the parking.  A parked thread may also hold a lock the
// drain needs; the release covers that too.
//
// Linux only; elsewhere every function does nothing.
#pragma once

#include <chrono>

#if defined(__linux__)
#include <atomic>
#include <csignal>
#include <ctime>
#include <thread>

#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::platform {

struct ParkResult {
    int asked = 0;    ///< threads sent the park signal
    int parked = 0;   ///< of them, the ones that reached the handler before the wait ended
};

#if defined(__linux__)
namespace park_detail {

constexpr int kSlots = 1024;   // the engine runs a few dozen named threads at once; a full table only parks fewer

inline std::atomic<int> (&slots())[kSlots] {
    static std::atomic<int> s[kSlots] = {};
    return s;
}
inline std::atomic<int>& parked_count() {
    static std::atomic<int> n{0};
    return n;
}
inline std::atomic<bool>& released() {
    static std::atomic<bool> r{false};
    return r;
}
inline std::atomic<int>& park_signal() {   // 0: not installed
    static std::atomic<int> sig{0};
    return sig;
}
inline int self_tid() { return (int) syscall(SYS_gettid); }

// async-signal-safe: lock-free atomics and nanosleep(2).  Polls the release every millisecond (a parked thread costs
// nothing else); SA_RESTART resumes the system call the thread was in once it is released.
inline void on_park(int) {
    parked_count().fetch_add(1, std::memory_order_relaxed);
    const timespec ms{0, 1000000};
    while (!released().load(std::memory_order_acquire)) (void) nanosleep(&ms, nullptr);
}

inline bool handler_is_ours(int sig) {
    struct sigaction now{};
    return sigaction(sig, nullptr, &now) == 0 && (now.sa_flags & SA_SIGINFO) == 0 && now.sa_handler == on_park;
}

struct Entry {
    int index = -1;
    ~Entry() {
        if (index >= 0) slots()[index].store(0, std::memory_order_release);
    }
};

}  // namespace park_detail

/// Installs the park signal's handler.  Called once, from main, before any thread exists.  It takes a real-time signal
/// nobody has a handler for (from SIGRTMAX down), and gives up, leaving parking off, if there is none.
inline bool install_stop_park() {
    using namespace park_detail;
    if (park_signal().load() != 0) return true;
    for (int sig = SIGRTMAX - 1; sig >= SIGRTMIN + 2; --sig) {
        struct sigaction old{};
        if (sigaction(sig, nullptr, &old) != 0) continue;
        if (old.sa_handler != SIG_DFL || (old.sa_flags & SA_SIGINFO) != 0) continue;
        struct sigaction sa{};
        sa.sa_handler = on_park;
        sigfillset(&sa.sa_mask);   // nothing else runs on top of a parked thread
        sa.sa_flags = SA_RESTART;
        if (sigaction(sig, &sa, nullptr) != 0) continue;
        park_signal().store(sig);
        return true;
    }
    return false;
}

/// Marks the calling thread as one of the engine's own, to be parked on a stop.  Cheap; a second call does nothing.
inline void note_parkable_thread() {
    using namespace park_detail;
    thread_local Entry entry;
    if (entry.index >= 0) return;
    const int tid = self_tid();
    for (int i = 0; i < kSlots; ++i) {
        int expected = 0;
        if (slots()[i].compare_exchange_strong(expected, tid, std::memory_order_acq_rel)) {
            entry.index = i;
            return;
        }
    }
}

/// Sends the park signal to the main thread and every noted thread except the caller, and waits up to `wait` for them
/// to reach the handler (a thread inside a system call that cannot be interrupted gets there when it returns).  Does
/// nothing if a library has since put its own handler on the signal.
inline ParkResult park_engine_threads(std::chrono::milliseconds wait) {
    using namespace park_detail;
    ParkResult r;
    const int sig = park_signal().load();
    if (sig == 0 || !handler_is_ours(sig)) return r;
    released().store(false, std::memory_order_release);
    const int pid = (int) getpid();
    const int self = self_tid();
    const int before = parked_count().load();
    auto send = [&](int tid) {
        if (tid <= 0 || tid == self) return;
        if (syscall(SYS_tgkill, pid, tid, sig) == 0) ++r.asked;   // ESRCH: it has ended
    };
    send(pid);
    for (int i = 0; i < kSlots; ++i) {
        const int tid = slots()[i].load(std::memory_order_acquire);
        if (tid != pid) send(tid);
    }
    const auto until = std::chrono::steady_clock::now() + wait;
    while (parked_count().load() - before < r.asked && std::chrono::steady_clock::now() < until)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    r.parked = parked_count().load() - before;
    return r;
}

/// Lets the parked threads go on from where they were.
inline void release_parked_threads() { park_detail::released().store(true, std::memory_order_release); }
#else
inline bool install_stop_park() { return false; }
inline void note_parkable_thread() {}
inline ParkResult park_engine_threads(std::chrono::milliseconds) { return {}; }
inline void release_parked_threads() {}
#endif

}  // namespace strata::platform

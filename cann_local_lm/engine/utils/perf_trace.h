#ifndef CANN_LM_ENGINE_UTILS_PERF_TRACE_H
#define CANN_LM_ENGINE_UTILS_PERF_TRACE_H

#include "utils/debug_config.h"
#if CANN_LM_DEBUG

// Opt in before process start: CANN_LM_PERF_TRACE=/absolute/path/events.csv.
// Buffered in memory, written on normal process exit after workers are joined.
// Names/phases must be string literals. Durations are inclusive, monotonic us;
// nested/parallel spans must not be added together. No tensor/prompt payloads.
#include "utils/perf_timer.h"
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace cann_local_lm::engine {
struct PerfContextData {
    const char* phase = "setup";
    unsigned long long context = 0;
    long long step = -1;
};
inline PerfContextData& PerfCurrent() { static thread_local PerfContextData c; return c; }
struct PerfContext {
    PerfContextData previous;
    PerfContext(const char* phase, unsigned long long context = 0, long long step = -1)
        : previous(PerfCurrent()) { PerfCurrent() = {phase, context, step}; }
    ~PerfContext() { PerfCurrent() = previous; }
    PerfContext(const PerfContext&) = delete;
    PerfContext& operator=(const PerfContext&) = delete;
};
class PerfTrace {
    struct Event {
        const char* name;
        PerfContextData context;
        std::int64_t start, duration;
        unsigned long long thread;
        long long count;
    };
    FILE* file_ = nullptr;
    std::mutex mutex_;
    std::vector<Event> events_;
    size_t dropped_ = 0;
    PerfTrace() {
        const char* path = std::getenv("CANN_LM_PERF_TRACE");
        if (!path || !*path) return;
        file_ = std::fopen(path, "w");
        if (!file_) { std::perror("CANN_LM_PERF_TRACE"); return; }
        try { events_.reserve(65536); }
        catch (...) { std::fclose(file_); file_ = nullptr; }
    }
public:
    static PerfTrace& Get() { static PerfTrace sink; return sink; }
    bool Enabled() const { return file_ != nullptr; }
    void Add(const char* name, PerfContextData c, std::int64_t start, std::int64_t end, long long count) noexcept {
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (events_.size() == 1000000) { ++dropped_; return; }
            events_.push_back({name, c, start, end - start,
                static_cast<unsigned long long>(std::hash<std::thread::id>{}(std::this_thread::get_id())), count});
        } catch (...) { /* Profiling must never fail inference. */ }
    }
    ~PerfTrace() {
        if (!file_) return;
        std::fprintf(file_, "name,phase,context,step,start_us,duration_us,thread,count\n");
        for (const auto& e : events_)
            std::fprintf(file_, "%s,%s,%llu,%lld,%lld,%lld,%llu,%lld\n", e.name, e.context.phase,
                e.context.context, e.context.step, static_cast<long long>(e.start),
                static_cast<long long>(e.duration), e.thread, e.count);
        if (dropped_) std::fprintf(file_, "trace.dropped,setup,0,-1,0,0,0,%zu\n", dropped_);
        if (std::fclose(file_) != 0) std::perror("CANN_LM_PERF_TRACE close");
    }
};
class PerfSpan {
    const char* name_;
    PerfContextData context_;
    std::int64_t start_;
    long long count_;
public:
    explicit PerfSpan(const char* name, long long count = 0)
        : name_(name), context_(PerfCurrent()),
          start_(PerfTrace::Get().Enabled() ? NowUs() : 0), count_(count) {}
    void Stop() noexcept {
        if (!start_) return;
        const auto end = NowUs();
        PerfTrace::Get().Add(name_, context_, start_, end, count_);
        start_ = 0;
    }
    ~PerfSpan() { Stop(); }
    PerfSpan(const PerfSpan&) = delete;
    PerfSpan& operator=(const PerfSpan&) = delete;
};
} // namespace cann_local_lm::engine
#endif // CANN_LM_DEBUG
#endif

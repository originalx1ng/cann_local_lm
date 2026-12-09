#ifndef CANN_LM_ENGINE_UTILS_MEMORY_TRACE_H
#define CANN_LM_ENGINE_UTILS_MEMORY_TRACE_H

#include "utils/debug_config.h"
#if CANN_LM_DEBUG

// Opt-in diagnostic ledger. Buffer sizes and mmap lengths are NOT resident bytes.
// Uses the same clock/context as perf_trace; buffered until normal process exit.
#include "utils/perf_trace.h"
#include <atomic>
#include <cstring>
#include <string>

namespace cann_local_lm::engine {
class MemoryTrace {
    struct Event {
        std::int64_t time;
        PerfContextData context;
        std::string action, category, detail;
        std::uintptr_t object;
        std::int64_t bytes;
    };
    FILE* file_ = nullptr;
    std::mutex mutex_;
    std::vector<Event> events_;
    std::atomic<size_t> dropped_{0};
    MemoryTrace() noexcept {
        const char* path = std::getenv("CANN_LM_MEMORY_TRACE");
        if (!path || !*path) return;
        file_ = std::fopen(path, "w");
        if (!file_) { std::perror("CANN_LM_MEMORY_TRACE"); return; }
        try { events_.reserve(8192); }
        catch (...) { std::fclose(file_); file_ = nullptr; }
    }
    static void Quoted(FILE* f, const std::string& s) noexcept {
        std::fputc('"', f);
        for (char c : s) { if (c == '"') std::fputc('"', f); std::fputc(c, f); }
        std::fputc('"', f);
    }
public:
    static MemoryTrace& Get() { static MemoryTrace sink; return sink; }
    bool Enabled() const noexcept { return file_ != nullptr; }
    void Record(const char* action, const char* category, const void* object,
                std::int64_t bytes, const std::string& detail = {}) noexcept {
        if (!Enabled()) return;
        try {
            std::lock_guard<std::mutex> lock(mutex_);
            if (events_.size() >= 200000) { ++dropped_; return; }
            events_.push_back({NowUs(), PerfCurrent(), action, category, detail,
                               reinterpret_cast<std::uintptr_t>(object), bytes});
        } catch (...) { ++dropped_; }
    }
    // Failure to access procfs is explicitly recorded, never interpreted as zero.
    void Snapshot(const char* boundary) noexcept {
        if (!Enabled()) return;
        try {
            Record("boundary", "process", nullptr, 0, boundary);
            FILE* f = std::fopen("/proc/self/status", "r");
            if (!f) { Record("unknown", "process.status", nullptr, -1, boundary); return; }
            char line[256], key[80];
            unsigned long long kb;
            while (std::fgets(line, sizeof(line), f)) {
                if (std::sscanf(line, "%79[^:]: %llu kB", key, &kb) != 2) continue;
                if (std::strcmp(key, "VmRSS") && std::strcmp(key, "VmHWM") &&
                    std::strcmp(key, "VmSize") && std::strcmp(key, "VmSwap") &&
                    std::strcmp(key, "RssAnon") && std::strcmp(key, "RssFile") &&
                    std::strcmp(key, "RssShmem") && std::strcmp(key, "VmPTE")) continue;
                Record("counter", (std::string("process.") + key).c_str(), nullptr,
                       static_cast<std::int64_t>(kb * 1024), boundary);
            }
            std::fclose(f);
        } catch (...) { ++dropped_; }
    }
    template<class Desc>
    void Tensor(const void* object, size_t bytes, const Desc& desc) noexcept {
        if (!Enabled()) return;
        try {
            const bool kv = desc.tensorName.rfind("kv_cache_", 0) == 0;
            std::string detail = desc.tensorName + ";dtype=" + std::to_string(static_cast<int>(desc.dataType)) + ";shape=";
            for (auto d : desc.dims) detail += std::to_string(d) + ":";
            Record(bytes ? "alloc" : "unknown", kv ? "kv.buffer" : desc.tensorName.rfind("conv_state_layer_", 0) == 0 ? "linear.conv.buffer" : desc.tensorName.rfind("rstate_layer_", 0) == 0 ? "linear.recurrent.buffer" : "tensor.buffer", object,
                   bytes ? static_cast<std::int64_t>(bytes) : -1, detail);
        } catch (...) { ++dropped_; }
    }
    ~MemoryTrace() {
        if (!file_) return;
        std::fputs("sequence,time_us,phase,context,step,action,category,object,bytes,detail\n", file_);
        size_t sequence = 0;
        for (const auto& e : events_) {
            std::fprintf(file_, "%zu,%lld,%s,%llu,%lld,", sequence++, static_cast<long long>(e.time),
                         e.context.phase, e.context.context, e.context.step);
            Quoted(file_, e.action); std::fputc(',', file_); Quoted(file_, e.category);
            std::fprintf(file_, ",%llu,%lld,", static_cast<unsigned long long>(e.object), static_cast<long long>(e.bytes));
            Quoted(file_, e.detail); std::fputc('\n', file_);
        }
        if (dropped_) std::fprintf(file_, "%zu,%lld,setup,0,-1,error,trace.dropped,0,%zu,\n",
                                  sequence, static_cast<long long>(NowUs()), dropped_.load());
        if (std::fclose(file_) != 0) std::perror("CANN_LM_MEMORY_TRACE close");
    }
};
// Scope snapshots are intentionally diagnostic: procfs reads perturb timing.
struct MemoryScope {
    const char* end;
    MemoryScope(const char* before, const char* after) : end(after) { MemoryTrace::Get().Snapshot(before); }
    ~MemoryScope() { MemoryTrace::Get().Snapshot(end); }
};
} // namespace cann_local_lm::engine
#endif // CANN_LM_DEBUG
#endif

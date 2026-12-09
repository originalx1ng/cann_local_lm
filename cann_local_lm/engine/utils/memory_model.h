#ifndef CANN_LM_ENGINE_UTILS_MEMORY_MODEL_H
#define CANN_LM_ENGINE_UTILS_MEMORY_MODEL_H

#include "utils/debug_config.h"
#if CANN_LM_DEBUG
#include "utils/memory_trace.h"
#include "model_manager/model_manager.h"
#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <set>

namespace cann_local_lm::engine {
inline void TraceModelWeights(hiai::IModelManager& manager, const std::string& directory) noexcept {
    auto& trace = MemoryTrace::Get();
    if (!trace.Enabled()) return;
    try {
        trace.Snapshot("weights.loaded");
        trace.Record("unknown", "backend.workspace", &manager, -1,
                     "Whole-graph executor API exposes no workspace-size query in this build");
        std::ifstream f(std::filesystem::path(directory) / "meta.json");
        if (!f) { trace.Record("unknown", "weights.manifest", &manager, -1, directory); return; }
        const auto meta = nlohmann::json::parse(f);
        const auto& entries = meta.at("hash_to_weight_file");
        std::set<std::string> files;
        for (const auto& entry : entries.items()) {
            // Compiler manifests retain graph-relative prefixes; deployed files
            // are in the supplied weight directory. Stat payloads once, not once/hash.
            files.insert((std::filesystem::path(directory) /
                          std::filesystem::path(entry.value().get<std::string>()).filename()).string());
        }
        for (const auto& path : files) {
            std::error_code ec;
            const auto size = std::filesystem::file_size(path, ec);
            trace.Record(ec ? "unknown" : "artifact", "weights.compiled_file_bytes", &manager,
                         ec ? -1 : static_cast<std::int64_t>(size), path);
        }
        const char* query = std::getenv("CANN_LM_MEMORY_QUERY_WEIGHTS");
        if (!query || std::strcmp(query, "1")) return;
        PerfSpan query_span("memory.weight_query");
        trace.Snapshot("weights.query.before");
        size_t success = 0, failures = 0;
        for (const auto& entry : entries.items()) {
            std::shared_ptr<hiai::IBuffer> buffer;
            // Compiler hash is a candidate name, not assumed supported on every ROM.
            const auto status = manager.GetWeightBuffer(entry.key(), buffer);
            if (status == hiai::SUCCESS && buffer && buffer->GetData() && buffer->GetSize()) {
                ++success;
                trace.Record("weight_ref", "weights.exposed_range", buffer->GetData(),
                             static_cast<std::int64_t>(buffer->GetSize()), entry.key());
            } else {
                ++failures;
                trace.Record("unknown", "weights.query_failed", &manager, -1, entry.key());
                // Avoid hundreds of failing/logging calls if the ROM rejects this naming scheme.
                if (!success && failures >= 3) break;
            }
        }
        trace.Record("measure", "weights.query_coverage", &manager, static_cast<std::int64_t>(success),
                     "unit=names;attempted=" + std::to_string(success + failures) +
                     ";manifest_names=" + std::to_string(entries.size()));
        trace.Snapshot("weights.query.after");
    } catch (...) {
        trace.Record("unknown", "weights.inventory_failed", &manager, -1, directory);
    }
}
} // namespace cann_local_lm::engine
#endif // CANN_LM_DEBUG
#endif

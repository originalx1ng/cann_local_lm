// Standalone example: no production engine API or execution semantics are changed.
#include "api/c/c_api.h"
#include "core/component/tokenizer/tokenizer.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <time.h>

using json = nlohmann::json;
namespace lm = cann_local_lm::engine;
static long long now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
static json load(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot read " + path);
    return json::parse(file);
}
static void save(const std::string& path, const json& value) {
    std::ofstream file(path);
    file << value.dump(2) << '\n';
    if (!file) throw std::runtime_error("Cannot write " + path);
}
static json memory_sample() {
    json row{{"timestamp_us", now_us()}};
    auto read_fields = [](const std::string& path) {
        std::ifstream file(path); std::string line;
        json fields = json::object();
        while (std::getline(file, line)) {
            auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            try { fields[line.substr(0, colon)] = std::stoll(line.substr(colon + 1)); }
            catch (const std::exception&) {} // Non-numeric procfs fields.
        }
        return fields;
    };
    const auto mem = read_fields("/proc/meminfo");
    const auto proc = read_fields("/proc/self/status");
    const auto io = read_fields("/proc/self/io");
    row["system_used_gib"] = nullptr;
    row["process_rss_gib"] = nullptr;
    row["physical_read_bytes"] = nullptr;
    if (mem.contains("MemTotal") && mem.contains("MemAvailable"))
        row["system_used_gib"] = (mem["MemTotal"].get<double>() - mem["MemAvailable"].get<double>()) / 1048576.0;
    if (proc.contains("VmRSS")) row["process_rss_gib"] = proc["VmRSS"].get<double>() / 1048576.0;
    if (io.contains("read_bytes")) row["physical_read_bytes"] = io["read_bytes"];
    return row;
}
class MemorySampler {
    std::atomic<bool> stop_{false};
    std::thread worker_;
public:
    explicit MemorySampler(const std::string& output) {
        save(output + "/baseline.json", memory_sample());
        worker_ = std::thread([this, output]() {
            std::ofstream file(output + "/memory.jsonl");
            while (!stop_.load()) {
                file << memory_sample().dump() << '\n'; file.flush();
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }
    ~MemorySampler() { stop_ = true; if (worker_.joinable()) worker_.join(); }
};
static lm::TokenizerConfig tokenizer_config(const json& meta, const std::string& path) {
    const auto section = meta.at("tokenizer_config");
    lm::TokenizerConfig cfg;
    cfg.tokenizer_file = path;
    cfg.bos_token_id = section.value("bos_token_id", -1);
    cfg.eos_token_id = section.value("eos_token_id", -1);
    cfg.pad_token_id = meta.at("model_config").value("pad_token_id", -1);
    cfg.add_bos = section.value("add_bos", false);
    cfg.add_eos = section.value("add_eos", false);
    cfg.bos_token = section.value("bos_token", std::string());
    cfg.eos_token = section.value("eos_token", std::string());
    if (section.contains("special_tokens"))
        cfg.special_tokens = section["special_tokens"].get<std::unordered_map<std::string, int>>();
    return cfg;
}
static std::string remove_injected_bos(std::string text, const lm::TokenizerConfig& cfg) {
    if (cfg.add_bos && !cfg.bos_token.empty() && text.rfind(cfg.bos_token, 0) == 0)
        text.erase(0, cfg.bos_token.size());
    return text;
}
static size_t count(lm::TokenizerBase& tokenizer, const std::string& text) {
    std::vector<int> ids;
    lm::EncodeOptions opts; // Same add_special_tokens=true as engine Preprocessor.
    if (!tokenizer.encode(text, opts, &ids).ok()) throw std::runtime_error("Tokenizer encode failed");
    return ids.size();
}
static std::vector<size_t> boundaries(const std::string& text) {
    std::vector<size_t> result{0};
    for (size_t i = 1; i < text.size(); ++i)
        if ((static_cast<unsigned char>(text[i]) & 0xc0) != 0x80) result.push_back(i);
    result.push_back(text.size());
    return result;
}
static json align(json row, lm::TokenizerBase& tokenizer, const lm::TokenizerConfig& cfg) {
    const auto began = now_us();
    const auto original_prefix = row.at("prefix").get<std::string>();
    const auto prefix = remove_injected_bos(original_prefix, cfg);
    const auto suffix = row.at("suffix").get<std::string>();
    auto body = row.at("body").get<std::string>();
    const size_t target = row.at("target_tokens");
    auto size = [&](const std::string& value) { return count(tokenizer, prefix + value + suffix); };
    const auto original = size(body);
    if (size("") >= target) throw std::runtime_error("Protected task/template exceeds target");
    const auto seed = body;
    if (seed.empty()) throw std::runtime_error("Empty body");
    for (int i = 0; size(body) < target && i < 16; ++i) body += "\n" + seed;
    const auto cuts = boundaries(body);
    size_t lo = 0, hi = cuts.size() - 1;
    std::string best;
    size_t best_count = size(best);
    while (lo <= hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const auto candidate = body.substr(0, cuts[mid]);
        const size_t n = size(candidate);
        if (n <= target) {
            if (n >= best_count) { best = candidate; best_count = n; }
            if (n == target) break;
            lo = mid + 1;
        } else {
            if (mid == 0) break;
            hi = mid - 1;
        }
    }
    const std::vector<std::string> pads{"\n", "\n ", " ", "\n\n", " x", " 0", " .", " -",
                                         " z", "\n x", "\n\n x", " 0 0", "x", "0", ".", "-", "z"};
    for (int round = 0; best_count < target && round < 48; ++round) {
        bool progress = false;
        for (const auto& pad : pads) {
            const auto n = size(best + pad);
            if (n > best_count && n <= target) {
                best += pad; best_count = n; progress = true; break;
            }
        }
        if (!progress) break;
    }
    if (best_count != target) throw std::runtime_error("Cannot align exact input length");
    row["prompt"] = prefix + best + suffix;
    row["input_tokens"] = best_count;
    row["alignment"] = {{"algorithm", "utf8-prefix-search+residual-padding/v1"},
        {"original_tokens", original}, {"final_tokens", best_count}, {"task_preserved", true},
        {"template_bos_removed", prefix != original_prefix}, {"duration_us", now_us() - began}};
    row.erase("prefix"); row.erase("body"); row.erase("suffix");
    return row;
}
struct Token { unsigned id; long long us; std::string text; };
static void on_token(CANN_LMEngine_TokenId id, const char* text, size_t length, void* data) {
    auto* tokens = static_cast<std::vector<Token>*>(data);
    const auto stamp = now_us();
    tokens->push_back({id, stamp, text ? std::string(text, length) : std::string()});
}
static json run_case(CANN_LMEngine_Executor* engine, const json& row, int maximum,
                     const std::vector<const char*>& stops, const std::set<unsigned>& special, bool warmup) {
    json out = row;
    out["warmup"] = warmup;
    out["status"] = "failed";
    out["prepare_start_us"] = now_us();
    CANN_LMEngine_ContextId ctx = 0;
    auto status = CANN_LMEngine_ContextCreate(engine, &ctx);
    if (status != CANN_LM_ENGINE_SUCCESS) { out["error"] = "ContextCreate failed"; return out; }
    out["context_id"] = ctx;
    status = CANN_LMEngine_ExecutorSetContext(engine, ctx);
    out["context_ready_us"] = now_us();
    CANN_LMEngine_SamplingParams sampling{};
    sampling.temperature = 0; sampling.top_p = 1; sampling.repetition_penalty = 1; sampling.seed = 42;
    CANN_LMEngine_RequestOptions options{};
    options.max_tokens = maximum; options.stop_strings = stops.data(); options.stop_strings_count = stops.size();
    std::vector<Token> tokens; tokens.reserve(maximum + 1);
    CANN_LMEngine_Request* request = nullptr;
    CANN_LMEngine_Result result{};
    const auto memory_before = memory_sample();
    const auto submitted_start = now_us();
    if (status == CANN_LM_ENGINE_SUCCESS)
        status = CANN_LMEngine_ExecutorGenerateAsync(engine, row.at("prompt").get_ref<const std::string&>().c_str(),
                                                    &sampling, &options, &request, on_token, &tokens);
    if (status == CANN_LM_ENGINE_SUCCESS) status = CANN_LMEngine_RequestWait(request, &result);
    const auto end = now_us();
    out["start_us"] = submitted_start; out["end_us"] = end;
    out["memory_before"] = memory_before; out["memory_after"] = memory_sample();
    out["engine_status"] = static_cast<int>(status);
    out["finish_reason"] = static_cast<int>(result.finish_reason);
    out["completion_tokens"] = result.token_ids_count;
    out["output"] = result.text ? result.text : "";
    out["tokens"] = json::array();
    for (const auto& token : tokens)
        out["tokens"].push_back({{"id", token.id}, {"timestamp_us", token.us}, {"text", token.text},
                                  {"special", special.count(token.id) != 0}});
    out["fresh_context"] = true;
    out["cache_evidence"] = "new Context; engine owns per-Context PromptCache/KV/linear state";
    out["reported_cached_tokens"] = nullptr; // No public counter: do not invent a reported value.
    if (status == CANN_LM_ENGINE_SUCCESS && !tokens.empty()) out["status"] = "ok";
    else out["error"] = "Generation failed or returned no token";
    out["cleanup_begin_us"] = now_us();
    CANN_LMEngine_ResultDestroy(&result);
    if (request) CANN_LMEngine_RequestDestroy(request);
    const auto destroy = CANN_LMEngine_ContextDestroy(engine, ctx);
    out["cleanup_end_us"] = now_us();
    out["context_destroy_status"] = static_cast<int>(destroy);
    if (destroy != CANN_LM_ENGINE_SUCCESS) { out["status"] = "failed"; out["error"] = "ContextDestroy failed"; }
    return out;
}
int main(int argc, char** argv) {
    if (argc < 4 || argc > 5) {
        std::cerr << "Usage: benchmark-text CASES.json MODEL_DIR OUTPUT_DIR [--align-only]\n"; return 2;
    }
    const std::string cases_path = argv[1], root = argv[2], output = argv[3];
    const bool align_only = argc == 5 && std::string(argv[4]) == "--align-only";
    if (argc == 5 && !align_only) return 2;
    try {
        std::ofstream pid(output + "/runner.pid"); pid << getpid() << '\n'; pid.close();
        auto cases = load(cases_path);
        MemorySampler memory(output);
        const auto model = cases.at("model");
        const std::string meta_path = root + "/" + model.at("meta_json").get<std::string>();
        const std::string tk_path = root + "/tokenizer.json";
        const auto meta = load(meta_path);
        const auto cfg = tokenizer_config(meta, tk_path);
        const auto algorithm = model.at("tokenizer_type") == "Qwen" ? lm::Algorithm::Qwen : lm::Algorithm::BPE;
        std::unique_ptr<lm::TokenizerBase> tokenizer;
        if (!lm::TokenizerFactory::create(algorithm, cfg, &tokenizer).ok() || !tokenizer)
            throw std::runtime_error("Cannot create engine tokenizer");
        const int capacity = std::min(meta.at("model_config").at("kv_cache_max_len").get<int>(),
                                      meta.at("model_config").at("max_io_tokens").get<int>());
        const int maximum = cases.at("max_tokens");
        std::vector<json> aligned;
        std::ofstream alignment_file(output + "/aligned.jsonl");
        for (auto row : cases.at("cases")) {
            try {
                if (row.at("target_tokens").get<int>() + maximum + cases.at("context_reserve").get<int>() > capacity)
                    throw std::runtime_error("Compiled KV capacity is insufficient");
                row = align(row, *tokenizer, cfg);
                row["alignment_status"] = "ok";
            } catch (const std::exception& error) {
                row["alignment_status"] = "failed"; row["error"] = error.what();
                row.erase("prefix"); row.erase("body"); row.erase("suffix");
            }
            alignment_file << row.dump() << '\n'; alignment_file.flush();
            aligned.push_back(row);
        }
        auto warmup = remove_injected_bos(cases.at("warmup"), cfg);
        const auto warmup_tokens = count(*tokenizer, warmup);
        std::set<unsigned> special;
        for (const auto& item : load(tk_path).value("added_tokens", json::array()))
            if (item.value("special", false)) special.insert(item.at("id").get<unsigned>());
        for (const auto& item : cfg.special_tokens) special.insert(item.second);
        if (cfg.eos_token_id >= 0) special.insert(cfg.eos_token_id);
        if (cfg.bos_token_id >= 0) special.insert(cfg.bos_token_id);
        tokenizer.reset(); // Avoid duplicate tokenizer allocation in measured memory windows.
        if (align_only) return std::all_of(aligned.begin(), aligned.end(), [](const json& r) {
            return r.at("alignment_status") == "ok"; }) ? 0 : 1;
        const std::string prefill = root + "/prefill/prefill.omc", decode = root + "/decode/decode.omc";
        const std::string pw = root + "/prefill/weight", dw = root + "/decode/weight";
        CANN_LMEngine_ModelArtifact artifact{};
        artifact.prefill_omc_path = prefill.c_str(); artifact.decode_omc_path = decode.c_str();
        artifact.prefill_weight = pw.c_str(); artifact.decode_weight = dw.c_str(); artifact.meta_json_path = meta_path.c_str();
        const auto type = model.at("tokenizer_type").get<std::string>();
        const int chunk = meta.at("model_config").at("prefill_len").at(0);
        CANN_LMEngine_EngineOptions options{chunk, 1, 0, type.c_str(), tk_path.c_str()};
        CANN_LMEngine_Executor* raw = nullptr;
        const auto load_start = now_us();
        const auto status = CANN_LMEngine_ExecutorCreate(&artifact, &options, &raw);
        const auto loaded = now_us();
        if (status != CANN_LM_ENGINE_SUCCESS || !raw) throw std::runtime_error("Model load failed");
        std::unique_ptr<CANN_LMEngine_Executor, decltype(&CANN_LMEngine_ExecutorDestroy)> engine(raw, CANN_LMEngine_ExecutorDestroy);
        timespec boot{}; clock_gettime(CLOCK_BOOTTIME, &boot);
        const auto uptime_read_begin = now_us();
        double proc_uptime = -1;
        { std::ifstream uptime_file("/proc/uptime"); uptime_file >> proc_uptime; }
        const auto uptime_read_end = now_us();
        save(output + "/runtime.json", {{"model_load_ms", (loaded - load_start) / 1000.0},
            {"pid", getpid()}, {"kv_capacity", capacity}, {"prefill_chunk", chunk}, {"meta", meta},
            {"monotonic_us", uptime_read_begin}, {"boottime_us", static_cast<long long>(boot.tv_sec) * 1000000 + boot.tv_nsec / 1000},
            {"proc_uptime_s", proc_uptime}, {"uptime_read_begin_us", uptime_read_begin}, {"uptime_read_end_us", uptime_read_end}});
        const auto stop_strings = model.at("stop_strings").get<std::vector<std::string>>();
        std::vector<const char*> stops;
        for (const auto& stop : stop_strings) stops.push_back(stop.c_str());
        const auto warmup_begin = now_us();
        auto warm = run_case(raw, {{"id", "warmup"}, {"prompt", warmup}, {"input_tokens", warmup_tokens}}, 8, stops, special, true);
        const auto warmup_end = now_us();
        save(output + "/warmup.json", warm);
        if (warm.at("status") != "ok") throw std::runtime_error("Warmup failed");
        std::ofstream records(output + "/records.jsonl");
        if (!records) throw std::runtime_error("Cannot write records.jsonl");
        int failures = 0;
        for (const auto& row : aligned) {
            json record;
            if (row.at("alignment_status") == "ok") record = run_case(raw, row, maximum, stops, special, false);
            else { record = row; record["status"] = "failed"; record["warmup"] = false; }
            record["model"] = model.at("id");
            record["dataset_sha256"] = cases.at("dataset_sha256");
            records << record.dump(-1, ' ', false, json::error_handler_t::replace) << '\n'; records.flush();
            if (record.at("status") != "ok") ++failures;
            std::cerr << record.at("id") << " " << record.at("status") << '\n';
        }
        const auto unload_begin = now_us();
        engine.reset();
        const auto unload_end = now_us();
        save(output + "/lifecycle.json", {{"model_load_begin_us", load_start}, {"model_load_end_us", loaded},
            {"warmup_begin_us", warmup_begin}, {"warmup_end_us", warmup_end},
            {"model_unload_begin_us", unload_begin}, {"model_unload_end_us", unload_end}});
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        save(output + "/failure.json", {{"error", error.what()}});
        std::cerr << error.what() << '\n'; return 1;
    }
}

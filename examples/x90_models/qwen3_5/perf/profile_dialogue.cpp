#include "api/c/c_api.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

static long long now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct Token { unsigned id; long long us; };
static void on_token(CANN_LMEngine_TokenId id, const char*, size_t, void* data) {
    static_cast<std::vector<Token>*>(data)->push_back({static_cast<unsigned>(id), now_us()});
}
static std::string read(const std::string& path) {
    std::ifstream f(path);
    std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) text.pop_back();
    return text;
}
static std::string user_turn(const std::string& text) {
    return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}
static std::string followup(const std::string& prompt, const std::string& answer, const std::string& question) {
    std::string history = prompt + answer;
    const std::string end = "<|im_end|>";
    if (history.size() < end.size() || history.compare(history.size()-end.size(), end.size(), end) != 0)
        history += end;
    return history + "\n" + user_turn(question);
}

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) { std::fprintf(stderr, "Usage: profile-dialogue PREFIX MAX_TOKENS [smoke|dialogue]\n"); return 2; }
    const std::string prefix = argv[1];
    const std::string suite = argc == 4 ? argv[3] : "dialogue";
    if (suite != "smoke" && suite != "dialogue") return 2;
    const int max_tokens = std::atoi(argv[2]);
    if (max_tokens < 1 || max_tokens > 128) return 2;
    std::ofstream clocks(prefix + "-clock.csv");
    clocks << "event,monotonic_us,boottime_us,bracket_us\n";
    auto marker = [&](const char* event) {
        timespec boot{};
        const auto before = now_us();
        if (clock_gettime(CLOCK_BOOTTIME, &boot) != 0) std::exit(2);
        const auto after = now_us();
        clocks << event << ',' << (before+after)/2 << ','
               << static_cast<long long>(boot.tv_sec)*1000000+boot.tv_nsec/1000 << ',' << after-before << '\n';
        clocks.flush();
    };
    marker("process.start");
    { std::ofstream pid(prefix + ".pid"); pid << getpid() << '\n'; }
    std::this_thread::sleep_for(std::chrono::seconds(2));
    FILE* metrics = std::fopen((prefix + "-metrics.csv").c_str(), "w");
    FILE* tokens = std::fopen((prefix + "-tokens.csv").c_str(), "w");
    if (!metrics || !tokens || !clocks) return 2;
    std::fprintf(metrics, "case,repeat,context,create_us,set_us,submit_us,request_us,ttft_us,visible_tokens,total_tokens,status,maxrss_kb,minor_faults,major_faults,user_us,system_us,start_us,end_us,request_id,prepare_start_us,reset_us,previous_context,finish_reason,output_limit\n");
    std::fprintf(tokens, "case,repeat,index,token_id,timestamp_us,interval_us\n");
    CANN_LMEngine_ModelArtifact model{};
    model.prefill_omc_path = "e2e/prefill/prefill.omc";
    model.decode_omc_path = "e2e/decode/decode.omc";
    model.prefill_weight = "e2e/prefill/weight";
    model.decode_weight = "e2e/decode/weight";
    model.meta_json_path = "e2e/runtime_model.json";
    CANN_LMEngine_EngineOptions options{64, 1, 0, "Qwen", "e2e/tokenizer.json"};
    CANN_LMEngine_Executor* engine = nullptr;
    marker("model.load.begin");
    auto status = CANN_LMEngine_ExecutorCreate(&model, &options, &engine);
    marker("model.load.end");
    if (status != CANN_LM_ENGINE_SUCCESS || !engine) return 1;
    CANN_LMEngine_ContextId context = 0;
    int request_id = 0;
    bool ok = true;
    bool any_failed = false;
    auto run = [&](const std::string& label, int repeat, const std::string& prompt,
                   bool fresh, std::string* answer) {
        const auto prepare = now_us();
        const auto old_context = context;
        long long reset_us = 0, create_us = 0, set_us = 0;
        if (fresh) {
            if (context) {
                const auto t = now_us();
                status = CANN_LMEngine_ContextDestroy(engine, context);
                reset_us = now_us()-t;
                if (status != CANN_LM_ENGINE_SUCCESS) return false;
                context = 0;
            }
            const auto t = now_us();
            status = CANN_LMEngine_ContextCreate(engine, &context);
            create_us = now_us()-t;
            if (status != CANN_LM_ENGINE_SUCCESS) return false;
            const auto s = now_us();
            status = CANN_LMEngine_ExecutorSetContext(engine, context);
            set_us = now_us()-s;
            if (status != CANN_LM_ENGINE_SUCCESS) return false;
        }
        const std::string stem = prefix + "-" + label + "-" + std::to_string(repeat);
        { std::ofstream input(stem + "-prompt.txt"); input << prompt; if (!input) return false; }
        CANN_LMEngine_SamplingParams sampling{};
        sampling.temperature = 1; sampling.top_k = 1; sampling.top_p = 1;
        sampling.repetition_penalty = 1; sampling.seed = 99;
        const char* stops[] = {"<|im_end|>", "<|endoftext|>"};
        CANN_LMEngine_RequestOptions request{};
        request.max_tokens = max_tokens; request.stop_strings = stops; request.stop_strings_count = 2;
        std::vector<Token> captured;
        captured.reserve(max_tokens+1);
        CANN_LMEngine_Request* handle = nullptr;
        CANN_LMEngine_Result result{};
        rusage before{}, after{};
        getrusage(RUSAGE_SELF, &before);
        const auto start = now_us();
        status = CANN_LMEngine_ExecutorGenerateAsync(engine, prompt.c_str(), &sampling, &request, &handle, on_token, &captured);
        const auto submitted = now_us();
        if (status == CANN_LM_ENGINE_SUCCESS) status = CANN_LMEngine_RequestWait(handle, &result);
        const auto end = now_us();
        getrusage(RUSAGE_SELF, &after);
        const auto ttft = captured.empty() ? -1LL : captured[0].us-start;
        auto tvus = [](timeval t) { return static_cast<long long>(t.tv_sec)*1000000+t.tv_usec; };
        std::fprintf(metrics, "%s,%d,%llu,%lld,%lld,%lld,%lld,%lld,%zu,%zu,%d,%ld,%ld,%ld,%lld,%lld,%lld,%lld,%d,%lld,%lld,%llu,%d,%d\n",
            label.c_str(), repeat, static_cast<unsigned long long>(context), create_us, set_us,
            submitted-start, end-start, ttft, captured.size(), result.token_ids_count, status,
            after.ru_maxrss, after.ru_minflt-before.ru_minflt, after.ru_majflt-before.ru_majflt,
            tvus(after.ru_utime)-tvus(before.ru_utime), tvus(after.ru_stime)-tvus(before.ru_stime),
            start, end, ++request_id, prepare, reset_us, static_cast<unsigned long long>(old_context),
            static_cast<int>(result.finish_reason), max_tokens);
        for (size_t i=0; i<captured.size(); ++i)
            std::fprintf(tokens, "%s,%d,%zu,%u,%lld,%lld\n", label.c_str(), repeat, i, captured[i].id,
                         captured[i].us, captured[i].us-(i ? captured[i-1].us : start));
        *answer = result.text ? result.text : "";
        { std::ofstream text(stem + ".txt"); text << *answer; }
        { std::ofstream ids(stem + "-ids.txt");
          for (size_t i=0; i<result.token_ids_count; ++i) ids << result.token_ids[i] << '\n'; }
        std::fprintf(stderr, "request=%d case=%s repeat=%d context=%llu status=%d tokens=%zu ttft_ms=%.3f e2e_ms=%.3f finish=%d\n",
            request_id, label.c_str(), repeat, static_cast<unsigned long long>(context), status,
            result.token_ids_count, ttft/1000., (end-start)/1000., static_cast<int>(result.finish_reason));
        std::fflush(metrics); std::fflush(tokens); std::fflush(stderr);
        const bool success = status == CANN_LM_ENGINE_SUCCESS && result.token_ids_count > 0;
        CANN_LMEngine_ResultDestroy(&result);
        if (handle) CANN_LMEngine_RequestDestroy(handle);
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        any_failed = any_failed || !success;
        return true; // Keep failed requests as evidence and finish the scenario matrix.
    };
    if (suite == "smoke") {
        const auto prompt = read("short-initial.txt");
        std::string answer;
        ok = !prompt.empty() && run("short_single", 0, user_turn(prompt), true, &answer);
    } else for (const std::string kind : {"short", "long"}) {
        const auto initial = read(kind + "-initial.txt");
        const auto next = read(kind + "-followup.txt");
        const auto summary = read(kind + "-summary.txt");
        const auto compressed_question = read(kind + "-compressed-question.txt");
        if (initial.empty() || next.empty() || summary.empty() || compressed_question.empty()) { ok=false; break; }
        const std::string first_prompt = user_turn(initial);
        std::string answer;
        for (int repeat=0; repeat<2 && ok; ++repeat)
            ok = run(kind + "_single", repeat, first_prompt, true, &answer);
        for (int repeat=0; repeat<2 && ok; ++repeat) {
            ok = run(kind + "_dialogue_r1", repeat, first_prompt, true, &answer);
            if (!ok) break;
            const std::string second_prompt = followup(first_prompt, answer, next);
            ok = run(kind + "_dialogue_r2", repeat, second_prompt, false, &answer);
            if (!ok) break;
            // Explicit application compaction policy: replace transcript with a
            // prewritten factual summary and discard the old Context/KV cache.
            ok = run(kind + "_dialogue_r3", repeat, user_turn(summary + "\n\n" + compressed_question), true, &answer);
        }
        if (!ok) break;
    }
    marker("model.unload.begin");
    if (context) CANN_LMEngine_ContextDestroy(engine, context);
    CANN_LMEngine_ExecutorDestroy(engine);
    marker("model.unload.end");
    std::this_thread::sleep_for(std::chrono::seconds(2));
    std::fclose(metrics); std::fclose(tokens);
    return ok && request_id == (suite == "smoke" ? 1 : 16) && !any_failed ? 0 : 1;
}

#include "api/c/c_api.h"

#include <cstdio>
#include <string>

int main(int argc, char** argv)
{
    if (argc != 2 || !*argv[1]) {
        std::fprintf(stderr, "Usage: sh ask.sh 'your question'\n");
        return 2;
    }
    const std::string prompt = std::string("<|turn>user\n") + argv[1] + "<turn|>\n<|turn>model\n";
    CANN_LMEngine_ModelArtifact model{};
    model.prefill_omc_path = "e2e/prefill/prefill.omc";
    model.decode_omc_path = "e2e/decode/decode.omc";
    model.prefill_weight = "e2e/prefill/weight";
    model.decode_weight = "e2e/decode/weight";
    model.meta_json_path = "e2e/model.json";
    CANN_LMEngine_EngineOptions options{1024, 1, 0, "BPE", "e2e/tokenizer.json"};
    CANN_LMEngine_Executor* engine = nullptr;
    auto status = CANN_LMEngine_ExecutorCreate(&model, &options, &engine);
    if (status != CANN_LM_ENGINE_SUCCESS || !engine) {
        std::fprintf(stderr, "Failed to load Gemma 4 (status %d).\n", status);
        return 1;
    }

    CANN_LMEngine_ContextId context = 0;
    status = CANN_LMEngine_ContextCreate(engine, &context);
    if (status == CANN_LM_ENGINE_SUCCESS)
        status = CANN_LMEngine_ExecutorSetContext(engine, context);

    CANN_LMEngine_SamplingParams sampling{};
    sampling.temperature = 1.0f;
    sampling.top_k = 1;
    sampling.top_p = 1.0f;
    sampling.repetition_penalty = 1.0f;
    sampling.seed = 99;
    const char* stops[] = {"<turn|>", "<eos>"};
    CANN_LMEngine_RequestOptions request{};
    request.max_tokens = 128;
    request.stop_strings = stops;
    request.stop_strings_count = 2;
    CANN_LMEngine_Result result{};
    if (status == CANN_LM_ENGINE_SUCCESS)
        status = CANN_LMEngine_ExecutorGenerate(engine, prompt.c_str(), &sampling, &request, &result);
    const bool generated = status == CANN_LM_ENGINE_SUCCESS && result.text && result.token_ids_count > 0;
    if (generated) {
        std::string answer(result.text);
        for (const std::string stop : stops) {
            if (answer.size() >= stop.size() && answer.compare(answer.size() - stop.size(), stop.size(), stop) == 0) {
                answer.resize(answer.size() - stop.size());
                break;
            }
        }
        std::puts(answer.c_str());
    } else {
        std::fprintf(stderr, "Gemma 4 generation failed (status %d, %zu tokens).\n", status, result.token_ids_count);
    }
    CANN_LMEngine_ResultDestroy(&result);
    if (context)
        CANN_LMEngine_ContextDestroy(engine, context);
    CANN_LMEngine_ExecutorDestroy(engine);
    return generated ? 0 : 1;
}

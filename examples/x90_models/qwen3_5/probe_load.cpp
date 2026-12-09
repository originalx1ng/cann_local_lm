#include "../../../cann_local_lm/engine/utils/debug_config.h"
// Distinguish an offline-model load failure from engine state/tensor binding.
#include "../../../operators/x90/test/common/nnrt_runtime.h"

int main(int argc, char** argv) {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage: probe_load MODEL.omc buffer|cache [WEIGHT_DIR]\n";
    return 2;
  }
  using namespace x90_nnrt;
  try {
    LOAD_API(OH_NNCompilation_ConstructWithOfflineModelBuffer);
    LOAD_API(OH_NNCompilation_ConstructForCache);
    LOAD_API(OH_NNCompilation_SetCache);
    LOAD_API(OH_NNCompilation_SetDevice);
    LOAD_API(OH_NNCompilation_Build);
    LOAD_API(OH_NNExecutor_Construct);
    LOAD_API(OH_NNExecutor_GetInputCount);
    LOAD_API(OH_NNExecutor_GetOutputCount);
    const auto model = Read(argv[1]);
    const auto device = Device();
    Session session;
    if (std::string(argv[2]) == "buffer") {
      session.compilation = OH_NNCompilation_ConstructWithOfflineModelBuffer(model.data(), model.size());
    } else if (std::string(argv[2]) == "cache") {
      session.compilation = OH_NNCompilation_ConstructForCache();
      if (session.compilation) Check(OH_NNCompilation_SetCache(session.compilation, argv[1], 0), "Set cache");
    } else {
      throw std::runtime_error("Expected buffer or cache");
    }
    if (!session.compilation) throw std::runtime_error("Construct compilation returned null");
    CANN_LM_DEBUG_ONLY(std::cout << "Compilation created: " << model.size() << " bytes\n" << std::flush;)
    Check(OH_NNCompilation_SetDevice(session.compilation, device), "Set device");
    Check(OH_NNCompilation_Build(session.compilation), "Build");
    CANN_LM_DEBUG_ONLY(std::cout << "Build succeeded\n" << std::flush;)
    session.executor = OH_NNExecutor_Construct(session.compilation);
    if (!session.executor) throw std::runtime_error("Construct executor returned null");
    size_t inputs = 0, outputs = 0;
    Check(OH_NNExecutor_GetInputCount(session.executor, &inputs), "Input count");
    Check(OH_NNExecutor_GetOutputCount(session.executor, &outputs), "Output count");
    CANN_LM_DEBUG_ONLY(std::cout << "Executor created: inputs=" << inputs << " outputs=" << outputs << std::endl;)
    if (argc == 4) {
      using InitWeights = OH_NN_ReturnCode (*)(OH_NNExecutor*, const char*);
      using DeinitWeights = OH_NN_ReturnCode (*)(OH_NNExecutor*);
      auto init = reinterpret_cast<InitWeights>(Symbol("HMS_HiAIExecutor_InitWeights"));
      auto deinit = reinterpret_cast<DeinitWeights>(Symbol("HMS_HiAIExecutor_DeinitWeights"));
      CANN_LM_DEBUG_ONLY(std::cout << "Initializing weights: " << argv[3] << std::endl;)
      Check(init(session.executor, argv[3]), "InitWeights");
      CANN_LM_DEBUG_ONLY(std::cout << "Weights initialized" << std::endl;)
      Check(deinit(session.executor), "DeinitWeights");
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
  return 0;
}

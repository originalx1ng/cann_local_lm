#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#include <chrono>
#include <filesystem>
#include "nnrt_runtime.h"

namespace {
using namespace x90_nnrt;

void Initialize(Session& session, const std::vector<char>& model, size_t device) {
  LOAD_API(OH_NNCompilation_ConstructWithOfflineModelBuffer);
  LOAD_API(OH_NNCompilation_SetDevice);
  LOAD_API(OH_NNCompilation_Build);
  LOAD_API(OH_NNExecutor_Construct);
  session.compilation = OH_NNCompilation_ConstructWithOfflineModelBuffer(model.data(), model.size());
  if (!session.compilation) throw std::runtime_error("Cannot construct compilation");
  Check(OH_NNCompilation_SetDevice(session.compilation, device), "Set device");
  Check(OH_NNCompilation_Build(session.compilation), "Build");
  session.executor = OH_NNExecutor_Construct(session.compilation);
  if (!session.executor) throw std::runtime_error("Cannot construct executor");
}

void Run(int argc, char** argv) {
  LOAD_API(OH_NNExecutor_GetInputCount);
  LOAD_API(OH_NNExecutor_GetOutputCount);
  LOAD_API(OH_NNTensor_GetDataBuffer);
  LOAD_API(OH_NNExecutor_RunSync);
  const auto model = Read(argv[1]);
  if (model.empty()) throw std::runtime_error("Empty model");
  const std::filesystem::path data(argv[2]), output(argv[3]);
  const std::string dtype(argv[4]);
  if (dtype != "float16" && dtype != "float32") throw std::runtime_error("Expected float16/float32");
  const auto type = dtype == "float16" ? OH_NN_FLOAT16 : OH_NN_FLOAT32;
  Session session;
  const auto device = Device();
  Initialize(session, model, device);
  size_t input_count = 0, output_count = 0;
  Check(OH_NNExecutor_GetInputCount(session.executor, &input_count), "Input count");
  Check(OH_NNExecutor_GetOutputCount(session.executor, &output_count), "Output count");
  if (input_count != static_cast<size_t>(argc - 6) || output_count != 1) {
    throw std::runtime_error("Unexpected model input/output count");
  }
  std::vector<NN_Tensor*> inputs;
  for (size_t i = 0; i < input_count; ++i) {
    const size_t bytes = std::stoull(argv[5 + i]);
    const auto content = Read((data / ("input" + std::to_string(i) + ".bin")).c_str());
    if (content.size() != bytes) throw std::runtime_error("Input size mismatch");
    inputs.push_back(Tensor(session, device, i, false, bytes, type));
    auto* buffer = OH_NNTensor_GetDataBuffer(inputs.back());
    if (!buffer) throw std::runtime_error("Null input buffer");
    std::memcpy(buffer, content.data(), bytes);
  }
  const size_t output_bytes = std::stoull(argv[argc - 1]);
  std::vector<NN_Tensor*> outputs{Tensor(session, device, 0, true, output_bytes, type)};
  CANN_LM_DEBUG_ONLY(const auto start = std::chrono::steady_clock::now();)
  Check(OH_NNExecutor_RunSync(session.executor, inputs.data(), inputs.size(), outputs.data(), 1), "RunSync");
  CANN_LM_DEBUG_ONLY(const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();)
  const auto* buffer = static_cast<const char*>(OH_NNTensor_GetDataBuffer(outputs[0]));
  if (!buffer) throw std::runtime_error("Null output buffer");
  std::filesystem::create_directories(output);
  std::ofstream stream(output / "output.bin", std::ios::binary);
  stream.write(buffer, output_bytes);
  stream.close();
  if (!stream) throw std::runtime_error("Output write failed");
  CANN_LM_DEBUG_ONLY(std::cout << "RunSync succeeded; inputs=" << input_count << " output_bytes=" << output_bytes
            << " elapsed_ms=" << elapsed << std::endl;)
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 7 || argc > 9) {
    std::cerr << "Usage: run_graph MODEL.omc DATA_DIR OUTPUT_DIR float16|float32 INPUT_BYTES... OUTPUT_BYTES\n";
    return 2;
  }
  try { Run(argc, argv); } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

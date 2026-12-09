#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#include "../common/nnrt_runtime.h"

namespace {
using namespace x90_nnrt;
void Run(char** argv) {
  auto model = Read(argv[1]);
  if (model.empty()) throw std::runtime_error("Empty model");
  LOAD_API(OH_NNCompilation_ConstructWithOfflineModelBuffer);
  LOAD_API(OH_NNCompilation_SetDevice);
  LOAD_API(OH_NNCompilation_Build);
  LOAD_API(OH_NNExecutor_Construct);
  LOAD_API(OH_NNExecutor_GetInputCount);
  LOAD_API(OH_NNExecutor_GetOutputCount);
  LOAD_API(OH_NNTensor_GetDataBuffer);
  LOAD_API(OH_NNExecutor_RunSync);
  Session session;
  const auto device = Device();
  session.compilation = OH_NNCompilation_ConstructWithOfflineModelBuffer(model.data(), model.size());
  if (!session.compilation) throw std::runtime_error("Cannot construct compilation");
  Check(OH_NNCompilation_SetDevice(session.compilation, device), "Set device");
  Check(OH_NNCompilation_Build(session.compilation), "Build");
  session.executor = OH_NNExecutor_Construct(session.compilation);
  if (!session.executor) throw std::runtime_error("Cannot construct executor");
  size_t inputs = 0, outputs = 0;
  Check(OH_NNExecutor_GetInputCount(session.executor, &inputs), "Input count");
  Check(OH_NNExecutor_GetOutputCount(session.executor, &outputs), "Output count");
  if (inputs != 2 || outputs != 1) throw std::runtime_error("Expected 2 inputs, 1 output");
  NN_Tensor* in[] = {Tensor(session, device, 0, false, 32768, OH_NN_FLOAT16), Tensor(session, device, 1, false, 32768, OH_NN_FLOAT16)};
  NN_Tensor* out[] = {Tensor(session, device, 0, true, 32768, OH_NN_FLOAT16)};
  for (size_t i = 0; i < 2; ++i) {
    auto data = Read(argv[2 + i]);
    if (data.size() != 32768) throw std::runtime_error("Expected 32768 input bytes");
    void* buffer = OH_NNTensor_GetDataBuffer(in[i]);
    if (!buffer) throw std::runtime_error("Null input buffer");
    std::memcpy(buffer, data.data(), data.size());
  }
  Check(OH_NNExecutor_RunSync(session.executor, in, 2, out, 1), "RunSync");
  const auto* buffer = static_cast<const char*>(OH_NNTensor_GetDataBuffer(out[0]));
  if (!buffer) throw std::runtime_error("Null output buffer");
  std::ofstream stream(argv[4], std::ios::binary);
  stream.write(buffer, 32768);
  stream.close();
  if (!stream) throw std::runtime_error("Cannot write output");
  CANN_LM_DEBUG_ONLY(std::cout << "X90Add RunSync succeeded; output bytes=32768\n";)
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    std::cerr << "Usage: run_add MODEL.omc X.bin Y.bin OUTPUT.bin\n";
    return 2;
  }
  try { Run(argv); } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

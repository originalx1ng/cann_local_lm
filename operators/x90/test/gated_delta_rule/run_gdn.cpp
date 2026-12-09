#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#include <chrono>
#include <filesystem>
#include "../common/nnrt_runtime.h"

namespace {
using namespace x90_nnrt;
constexpr size_t kStateBytes = 1 * 16 * 128 * 128 * 2;

struct Options {
  std::filesystem::path data, output, state_override;
  int tokens, steps;
};

struct DeviceIO {
  std::vector<size_t> bytes;
  std::vector<NN_Tensor*> inputs, outputs;
  std::vector<std::vector<char>> data;
  std::vector<void*> input_buffers;
  const char* output = nullptr;
  const char* state = nullptr;
};

void Write(const std::filesystem::path& path, const char* data, size_t size) {
  std::ofstream stream(path, std::ios::binary);
  stream.write(data, size);
  stream.close();
  if (!stream) throw std::runtime_error("Cannot write " + path.string());
}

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

DeviceIO CreateIO(Session& session, size_t device, const Options& options) {
  LOAD_API(OH_NNExecutor_GetInputCount);
  LOAD_API(OH_NNExecutor_GetOutputCount);
  LOAD_API(OH_NNTensor_GetDataBuffer);
  size_t inputs = 0, outputs = 0;
  Check(OH_NNExecutor_GetInputCount(session.executor, &inputs), "Input count");
  Check(OH_NNExecutor_GetOutputCount(session.executor, &outputs), "Output count");
  if ((inputs != 6 && inputs != 7) || outputs != 2) {
    throw std::runtime_error("Expected 6/7 inputs and 2 outputs");
  }
  DeviceIO io;
  const size_t q_bytes = options.tokens * 16 * 128 * 2;
  io.bytes = {q_bytes, q_bytes, q_bytes, static_cast<size_t>(options.tokens * 16 * 2),
              kStateBytes, 4, static_cast<size_t>(options.tokens * 16 * 4)};
  const std::vector<const char*> names{
      "query.bin", "key.bin", "value.bin", "beta.bin", "initial_state.bin", "lengths.bin", "g.bin"};
  for (size_t i = 0; i < inputs; ++i) {
    const auto type = i == 5 ? OH_NN_INT32 : i == 6 ? OH_NN_FLOAT32 : OH_NN_FLOAT16;
    io.inputs.push_back(Tensor(session, device, i, false, io.bytes[i], type));
    const auto path = i == 4 && !options.state_override.empty() ? options.state_override : options.data / names[i];
    io.data.push_back(Read(path.c_str()));
    if (io.data.back().size() != io.bytes[i] * (i == 4 ? 1 : options.steps)) {
      throw std::runtime_error(std::string("Unexpected bytes: ") + names[i]);
    }
    auto* buffer = OH_NNTensor_GetDataBuffer(io.inputs.back());
    if (!buffer) throw std::runtime_error("Null input buffer");
    io.input_buffers.push_back(buffer);
  }
  io.outputs.push_back(Tensor(session, device, 0, true, q_bytes, OH_NN_FLOAT16));
  io.outputs.push_back(Tensor(session, device, 1, true, kStateBytes, OH_NN_FLOAT16));
  io.output = static_cast<const char*>(OH_NNTensor_GetDataBuffer(io.outputs[0]));
  io.state = static_cast<const char*>(OH_NNTensor_GetDataBuffer(io.outputs[1]));
  if (!io.output || !io.state) throw std::runtime_error("Null output buffer");
  return io;
}

std::vector<char> Execute(Session& session, DeviceIO& io, const Options& options CANN_LM_DEBUG_ONLY(, double& elapsed_ms)) {
  LOAD_API(OH_NNExecutor_RunSync);
  std::vector<char> outputs(io.bytes[0] * options.steps);
  std::memcpy(io.input_buffers[4], io.data[4].data(), kStateBytes);
  for (int step = 0; step < options.steps; ++step) {
    for (size_t i = 0; i < io.inputs.size(); ++i) {
      if (i != 4) std::memcpy(io.input_buffers[i], io.data[i].data() + step * io.bytes[i], io.bytes[i]);
    }
    int32_t length;
    std::memcpy(&length, io.input_buffers[5], sizeof(length));
    if (length < 0 || length > options.tokens) throw std::runtime_error("Invalid sequence length");
    CANN_LM_DEBUG_ONLY(const auto start = std::chrono::steady_clock::now();)
    Check(OH_NNExecutor_RunSync(session.executor, io.inputs.data(), io.inputs.size(),
                               io.outputs.data(), io.outputs.size()), "RunSync");
    CANN_LM_DEBUG_ONLY(elapsed_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();)
    std::memcpy(outputs.data() + step * io.bytes[0], io.output, io.bytes[0]);
    if (step + 1 != options.steps) std::memcpy(io.input_buffers[4], io.state, kStateBytes);
  }
  return outputs;
}

void Run(char** argv) {
  const auto model = Read(argv[1]);
  const Options options{argv[2], argv[3], argv[6] ? argv[6] : "", std::stoi(argv[4]), std::stoi(argv[5])};
  if (model.empty() || (options.tokens != 1 && options.tokens != 64) || options.steps < 1 || options.steps > 1024) {
    throw std::runtime_error("Expected nonempty model, T=1/64 and steps in [1,1024]");
  }
  Session session;
  const auto device = Device();
  Initialize(session, model, device);
  auto io = CreateIO(session, device, options);
  CANN_LM_DEBUG_ONLY(double elapsed_ms = 0;)
  const auto outputs = Execute(session, io, options CANN_LM_DEBUG_ONLY(, elapsed_ms));
  std::filesystem::create_directories(options.output);
  Write(options.output / "output.bin", outputs.data(), outputs.size());
  Write(options.output / "final_state.bin", io.state, kStateBytes);
  CANN_LM_DEBUG_ONLY(std::cout << "GDN RunSync succeeded; T=" << options.tokens << " steps=" << options.steps
            << " inputs=" << io.inputs.size() << " output_bytes=" << outputs.size()
            << " state_bytes=" << kStateBytes << " total_ms=" << elapsed_ms << std::endl;)
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) {
    std::cerr << "Usage: run_gdn MODEL.omc DATA_DIR OUTPUT_DIR TOKENS STEPS [INITIAL_STATE.bin]\n";
    return 2;
  }
  try { Run(argv); } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

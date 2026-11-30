#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include "neural_network_runtime/neural_network_core.h"

namespace {
void* OpenLibrary(const char* path) {
  void* handle = dlopen(path, RTLD_LAZY | RTLD_GLOBAL);
  if (!handle) {
    const char* error = dlerror();
    throw std::runtime_error(std::string("Cannot load ") + path + ": " +
                             (error ? error : "unknown loader error"));
  }
  return handle;
}

void* Symbol(const char* name) {
  // Match the engine's hiai_acl loader: foundation registers the HiAI backend
  // before NNRT enumerates devices; failure must not look like an empty device list.
  static void* hiai = OpenLibrary("/system/lib64/ndk/libhiai_foundation.so");
  static void* core = OpenLibrary("/system/lib64/ndk/libneural_network_core.so");
  void* symbol = core ? dlsym(core, name) : nullptr;
  if (!symbol && hiai) symbol = dlsym(hiai, name);
  if (!symbol) throw std::runtime_error(std::string("Missing NDK symbol: ") + name);
  return symbol;
}
#define LOAD_API(name) auto name = reinterpret_cast<decltype(&::name)>(Symbol(#name))

void Check(OH_NN_ReturnCode status, const char* stage) {
  if (status != OH_NN_SUCCESS) {
    throw std::runtime_error(std::string(stage) + ": status=" + std::to_string(status));
  }
}

std::vector<char> Read(const char* path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error(std::string("Cannot open ") + path);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

size_t Device() {
  LOAD_API(OH_NNDevice_GetAllDevicesID);
  LOAD_API(OH_NNDevice_GetName);
  LOAD_API(OH_NNDevice_GetType);
  const size_t* ids = nullptr;
  uint32_t count = 0;
  Check(OH_NNDevice_GetAllDevicesID(&ids, &count), "List devices");
  std::cout << "NNRT devices=" << count << std::endl;
  for (uint32_t i = 0; i < count; ++i) {
    const char* name = nullptr;
    Check(OH_NNDevice_GetName(ids[i], &name), "Device name");
    OH_NN_DeviceType type = OH_NN_CPU;
    Check(OH_NNDevice_GetType(ids[i], &type), "Device type");
    std::cout << "NNRT device id=" << ids[i] << " name=" << (name ? name : "")
              << " type=" << type << std::endl;
    if (type == OH_NN_ACCELERATOR) return ids[i];
  }
  throw std::runtime_error("No NNRT accelerator available; CPU fallback is disabled");
}

struct Session {
  OH_NNCompilation* compilation = nullptr;
  OH_NNExecutor* executor = nullptr;
  std::vector<NN_Tensor*> tensors;
  ~Session() {
    try {
      LOAD_API(OH_NNTensor_Destroy);
      LOAD_API(OH_NNExecutor_Destroy);
      LOAD_API(OH_NNCompilation_Destroy);
      for (auto& tensor : tensors) OH_NNTensor_Destroy(&tensor);
      if (executor) OH_NNExecutor_Destroy(&executor);
      if (compilation) OH_NNCompilation_Destroy(&compilation);
    } catch (...) {}  // Do not mask the original loader/runtime error.
  }
};

NN_Tensor* Tensor(Session& session, size_t device, size_t index, bool output) {
  LOAD_API(OH_NNExecutor_CreateInputTensorDesc);
  LOAD_API(OH_NNExecutor_CreateOutputTensorDesc);
  LOAD_API(OH_NNTensorDesc_Destroy);
  LOAD_API(OH_NNTensorDesc_GetByteSize);
  LOAD_API(OH_NNTensorDesc_GetDataType);
  LOAD_API(OH_NNTensor_Create);
  auto* desc = output ? OH_NNExecutor_CreateOutputTensorDesc(session.executor, index)
                      : OH_NNExecutor_CreateInputTensorDesc(session.executor, index);
  if (!desc) throw std::runtime_error("Cannot create tensor descriptor");
  size_t size = 0;
  OH_NN_DataType dtype;
  auto size_status = OH_NNTensorDesc_GetByteSize(desc, &size);
  auto type_status = OH_NNTensorDesc_GetDataType(desc, &dtype);
  if (size_status != OH_NN_SUCCESS || type_status != OH_NN_SUCCESS ||
      size != 8 * 2048 * 2 || dtype != OH_NN_FLOAT16) {
    OH_NNTensorDesc_Destroy(&desc);
    throw std::runtime_error("Unexpected Add tensor ABI");
  }
  auto* tensor = OH_NNTensor_Create(device, desc);
  OH_NNTensorDesc_Destroy(&desc);
  if (!tensor) throw std::runtime_error("Cannot allocate tensor");
  session.tensors.push_back(tensor);
  return tensor;
}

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
  NN_Tensor* in[] = {Tensor(session, device, 0, false), Tensor(session, device, 1, false)};
  NN_Tensor* out[] = {Tensor(session, device, 0, true)};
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
  std::cout << "X90Add RunSync succeeded; output bytes=32768\n";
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

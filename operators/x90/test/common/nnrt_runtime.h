#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#pragma once
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include "neural_network_runtime/neural_network_core.h"

namespace x90_nnrt {
inline void* OpenLibrary(const char* path) {
  void* handle = dlopen(path, RTLD_LAZY | RTLD_GLOBAL);
  if (!handle) {
    const char* error = dlerror();
    throw std::runtime_error(std::string("Cannot load ") + path + ": " +
                             (error ? error : "unknown loader error"));
  }
  return handle;
}

inline void* Symbol(const char* name) {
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

inline void Check(OH_NN_ReturnCode status, const char* stage) {
  if (status != OH_NN_SUCCESS) {
    throw std::runtime_error(std::string(stage) + ": status=" + std::to_string(status));
  }
}

inline std::vector<char> Read(const char* path) {
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error(std::string("Cannot open ") + path);
  return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

inline size_t Device() {
  LOAD_API(OH_NNDevice_GetAllDevicesID);
  CANN_LM_DEBUG_ONLY(LOAD_API(OH_NNDevice_GetName);)
  LOAD_API(OH_NNDevice_GetType);
  const size_t* ids = nullptr;
  uint32_t count = 0;
  Check(OH_NNDevice_GetAllDevicesID(&ids, &count), "List devices");
  CANN_LM_DEBUG_ONLY(std::cout << "NNRT devices=" << count << std::endl;)
  for (uint32_t i = 0; i < count; ++i) {
    CANN_LM_DEBUG_ONLY(const char* name = nullptr;)
    CANN_LM_DEBUG_ONLY(Check(OH_NNDevice_GetName(ids[i], &name), "Device name");)
    OH_NN_DeviceType type = OH_NN_CPU;
    Check(OH_NNDevice_GetType(ids[i], &type), "Device type");
    CANN_LM_DEBUG_ONLY(std::cout << "NNRT device id=" << ids[i] << " name=" << (name ? name : "")
              << " type=" << type << std::endl;)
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

inline NN_Tensor* Tensor(Session& session, size_t device, size_t index, bool output,
                  size_t expected_bytes, OH_NN_DataType expected_type) {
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
      size != expected_bytes || dtype != expected_type) {
    OH_NNTensorDesc_Destroy(&desc);
    throw std::runtime_error("Unexpected tensor ABI");
  }
  auto* tensor = OH_NNTensor_Create(device, desc);
  OH_NNTensorDesc_Destroy(&desc);
  if (!tensor) throw std::runtime_error("Cannot allocate tensor");
  session.tensors.push_back(tensor);
  return tensor;
}

}  // namespace x90_nnrt

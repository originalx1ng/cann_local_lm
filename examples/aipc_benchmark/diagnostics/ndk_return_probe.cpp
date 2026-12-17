// Diagnostic executable interposition only; production engine is unchanged.
#include "model_manager/general_model_manager/ndk/hiai_ndk/hiai_ndk_nncore.h"
#include "model_manager/general_model_manager/ndk/hiai_ndk/ndk_proxy.h"
#include <atomic>
#include <chrono>
#include <cstdio>

namespace hiai {
Status ConvertOHStatusToHIAI(OH_NN_ReturnCode);
static long long timestamp_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
Status HIAI_NDK_NNExecutor_RunSync(OH_NNExecutor* executor, std::vector<NN_Tensor*> inputs,
                                 std::vector<NN_Tensor*> outputs) {
    static std::atomic<unsigned long long> calls{0};
    const auto call=++calls;
    auto function=reinterpret_cast<decltype(OH_NNExecutor_RunSync)*>(NDKProxy::GetSymbol("OH_NNExecutor_RunSync"));
    if (!function) {
        std::fprintf(stderr,"AIPC_NDK missing_RunSync_symbol\n"); std::fflush(stderr);
        return FAILURE;
    }
    const auto begin=timestamp_us();
    std::fprintf(stderr,"AIPC_NDK_BEGIN call=%llu timestamp_us=%lld executor=%p inputs=%zu outputs=%zu\n",
                 call,begin,static_cast<void*>(executor),inputs.size(),outputs.size());
    std::fflush(stderr);
    const auto raw=function(executor,inputs.data(),inputs.size(),outputs.data(),outputs.size());
    const auto end=timestamp_us();
    const auto mapped=ConvertOHStatusToHIAI(raw);
    std::fprintf(stderr,"AIPC_NDK_END call=%llu timestamp_us=%lld duration_us=%lld raw_code=%d mapped_code=%d\n",
                 call,end,end-begin,static_cast<int>(raw),static_cast<int>(mapped));
    std::fflush(stderr);
    return mapped;
}
}

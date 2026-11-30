#include "simple_kernel.h"
extern "C" __global__ __aicore__ void x90_depthwise_conv1_d(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling) {
  GET_TILING_DATA(t, tiling);
  x90_simple::Config config{t.total, t.width, t.inner, t.length, t.channels, t.padding, t.has_bias,
                            t.beta, t.threshold, t.eps};
  x90_simple::Kernel<DTYPE_X, 3> kernel;
  kernel.Init(x, weight, bias, y, config);
  kernel.Run();
}

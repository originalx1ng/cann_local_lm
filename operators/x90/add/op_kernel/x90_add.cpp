#include "kernel_operator.h"

namespace {
constexpr uint32_t kTile = 2048;
class AddKernel {
 public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, uint32_t length) {
    length_ = length;
    x_.SetGlobalBuffer((__gm__ half*)x, length);
    y_.SetGlobalBuffer((__gm__ half*)y, length);
    z_.SetGlobalBuffer((__gm__ half*)z, length);
    pipe_.InitBuffer(xq_, 1, kTile * sizeof(half));
    pipe_.InitBuffer(yq_, 1, kTile * sizeof(half));
    pipe_.InitBuffer(zq_, 1, kTile * sizeof(half));
  }

  __aicore__ inline void Run() {
    for (uint32_t offset = 0; offset < length_;) {
      const uint32_t count = length_ - offset < kTile ? length_ - offset : kTile;
      auto x = xq_.AllocTensor<half>();
      auto y = yq_.AllocTensor<half>();
      AscendC::DataCopy(x, x_[offset], count);
      AscendC::DataCopy(y, y_[offset], count);
      xq_.EnQue(x);
      yq_.EnQue(y);
      x = xq_.DeQue<half>();
      y = yq_.DeQue<half>();
      auto z = zq_.AllocTensor<half>();
      AscendC::Add(z, x, y, count);
      zq_.EnQue(z);
      xq_.FreeTensor(x);
      yq_.FreeTensor(y);
      z = zq_.DeQue<half>();
      AscendC::DataCopy(z_[offset], z, count);
      zq_.FreeTensor(z);
      offset += count;
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TQue<AscendC::QuePosition::VECIN, 1> xq_, yq_;
  AscendC::TQue<AscendC::QuePosition::VECOUT, 1> zq_;
  AscendC::GlobalTensor<half> x_, y_, z_;
  uint32_t length_;
};
}  // namespace

extern "C" __global__ __aicore__ void x90_add(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
  GET_TILING_DATA(data, tiling);
  AddKernel kernel;
  kernel.Init(x, y, z, data.total_length);
  kernel.Run();
}

#pragma once
#include "kernel_operator.h"

namespace x90_simple {
using namespace AscendC;
constexpr uint32_t kTile = 256;
struct Config {
  uint32_t total, width, inner, length, channels, padding, has_bias;
  float beta, threshold, eps;
};

template<typename T, int Kind>
class Kernel {
 public:
  __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR y, Config config) {
    c_ = config;
    x_.SetGlobalBuffer((__gm__ T*)x);
    y_.SetGlobalBuffer((__gm__ T*)y);
    if constexpr (Kind == 3) {
      w_.SetGlobalBuffer((__gm__ T*)weight);
      if (c_.has_bias) b_.SetGlobalBuffer((__gm__ T*)bias);
    }
    pipe_.InitBuffer(raw_, kTile * sizeof(T));
    pipe_.InitBuffer(a_, kTile * sizeof(float));
    pipe_.InitBuffer(bf_, kTile * sizeof(float));
    pipe_.InitBuffer(temp_, kTile * sizeof(float));
    pipe_.InitBuffer(result_, kTile * sizeof(float));
    pipe_.InitBuffer(scratch_, kTile * sizeof(float));
    pipe_.InitBuffer(sum_, 32);
  }

  __aicore__ inline void Run() {
    if constexpr (Kind == 2 || Kind == 3) {
      // GetValue uses the scalar DCache. GE reuses GM buffers between
      // operators; preceding DMA/vector writes do not invalidate that cache.
      // Refresh before any scalar reads of x, weight or bias in this kernel.
      DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(x_);
    }
    if constexpr (Kind == 2) {
      Normalize();
    } else {
      for (uint32_t offset = GetBlockIdx() * kTile; offset < c_.total; offset += GetBlockNum() * kTile) {
        const uint32_t count = c_.total - offset < kTile ? c_.total - offset : kTile;
        if constexpr (Kind == 3) Conv(offset, count);
        else Unary(offset, count);
        Store(offset, count);
      }
    }
  }

 private:
  template<HardEvent E> __aicore__ inline void Fence() {
    const auto id = pipe_.FetchEventID(E);
    SetFlag<E>(id); WaitFlag<E>(id);
  }
  __aicore__ inline void Load(uint32_t offset, uint32_t count) {
    DataCopyPad(raw_.Get<T>(), x_[offset], DataCopyExtParams{1, count * sizeof(T), 0, 0, 0},
                DataCopyPadExtParams<T>{false, 0, 0, 0});
    Fence<HardEvent::MTE2_V>();
    if constexpr (sizeof(T) == 2) Cast(a_.Get<float>(), raw_.Get<T>(), RoundMode::CAST_NONE, count);
    else DataCopy(a_.Get<float>(), raw_.Get<float>(), kTile);
    PipeBarrier<PIPE_V>();
  }
  __aicore__ inline void Store(uint32_t offset, uint32_t count) {
    if constexpr (sizeof(T) == 2) Cast(raw_.Get<T>(), result_.Get<float>(), RoundMode::CAST_RINT, count);
    else DataCopy(raw_.Get<float>(), result_.Get<float>(), kTile);
    Fence<HardEvent::V_MTE3>();
    DataCopyPad(y_[offset], raw_.Get<T>(), DataCopyExtParams{1, count * sizeof(T), 0, 0, 0});
    Fence<HardEvent::MTE3_MTE2>();
    Fence<HardEvent::MTE3_V>();
  }
  __aicore__ inline void Unary(uint32_t offset, uint32_t count) {
    Load(offset, count);
    auto a = a_.Get<float>(), b = bf_.Get<float>(), tmp = temp_.Get<float>(), out = result_.Get<float>();
    if constexpr (Kind == 0) {
      Muls(b, a, -1.f, count); PipeBarrier<PIPE_V>();
      Exp(b, b, count); PipeBarrier<PIPE_V>();
      Adds(b, b, 1.f, count); PipeBarrier<PIPE_V>();
      Div(out, a, b, count); PipeBarrier<PIPE_V>();
    } else {
      Muls(b, a, c_.beta, count); PipeBarrier<PIPE_V>();
      Abs(tmp, b, count); PipeBarrier<PIPE_V>();
      Muls(tmp, tmp, -1.f, count); PipeBarrier<PIPE_V>();
      Exp(tmp, tmp, count); PipeBarrier<PIPE_V>();
      Adds(out, tmp, 1.f, count); PipeBarrier<PIPE_V>();
      Ln(out, out, count); Fence<HardEvent::V_S>();
      for (uint32_t i = 0; i < count; ++i) {
        const float z = b.GetValue(i), e = tmp.GetValue(i);
        const float correction = e < 0.01f ? e * (1.f - e * (0.5f - e / 3.f)) : out.GetValue(i);
        const float value = z > c_.threshold ? a.GetValue(i) : ((z > 0.f ? z : 0.f) + correction) / c_.beta;
        out.SetValue(i, value);
      }
      Fence<HardEvent::S_V>();
    }
  }
  __aicore__ inline void Conv(uint32_t offset, uint32_t count) {
    auto out = result_.Get<float>();
    const uint32_t length_out = c_.length + 2 * c_.padding - 3;
    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t flat = offset + i, channel = (flat / length_out) % c_.channels;
      const uint32_t row = flat / length_out;
      const int32_t first = static_cast<int32_t>(flat % length_out) - static_cast<int32_t>(c_.padding);
      float value = 0.f;
      for (uint32_t k = 0; k < 4; ++k) {
        const int32_t pos = first + k;
        if (pos >= 0 && pos < static_cast<int32_t>(c_.length)) {
          value += static_cast<float>(x_.GetValue(row * c_.length + pos)) *
                   static_cast<float>(w_.GetValue(channel * 4 + k));
        }
      }
      if (c_.has_bias) value += static_cast<float>(b_.GetValue(channel));
      out.SetValue(i, value);
    }
    Fence<HardEvent::S_V>();
  }
  __aicore__ inline void Normalize() {
    auto a = a_.Get<float>(), tmp = temp_.Get<float>(), out = result_.Get<float>();
    for (uint32_t row = 0; row < c_.total / c_.width; ++row) {
      const uint32_t base = row / c_.inner * c_.width * c_.inner + row % c_.inner;
      for (uint32_t i = 0; i < c_.width; ++i) a.SetValue(i, static_cast<float>(x_.GetValue(base + i * c_.inner)));
      Fence<HardEvent::S_V>();
      Mul(tmp, a, a, c_.width); PipeBarrier<PIPE_V>();
      ReduceSum(sum_.Get<float>(), tmp, scratch_.Get<float>(), c_.width); PipeBarrier<PIPE_V>();
      Adds(sum_.Get<float>(), sum_.Get<float>(), c_.eps, 1); Fence<HardEvent::V_S>();
      const float squared_norm = sum_.Get<float>().GetValue(0);
      Rsqrt(sum_.Get<float>(), sum_.Get<float>(), 1); Fence<HardEvent::V_S>();
      float inv = sum_.Get<float>().GetValue(0);
      inv *= 1.5f - 0.5f * squared_norm * inv * inv;
      inv *= 1.5f - 0.5f * squared_norm * inv * inv;
      Muls(out, a, inv, c_.width); PipeBarrier<PIPE_V>();
      if (c_.inner == 1) Store(base, c_.width);
      else {
        Fence<HardEvent::V_S>();
        for (uint32_t i = 0; i < c_.width; ++i) y_.SetValue(base + i * c_.inner, static_cast<T>(out.GetValue(i)));
      }
    }
    if (c_.inner != 1) DataCacheCleanAndInvalid<T, CacheLine::ENTIRE_DATA_CACHE>(y_);
  }
  Config c_{};
  TPipe pipe_;
  GlobalTensor<T> x_, w_, b_, y_;
  TBuf<TPosition::VECCALC> raw_, a_, bf_, temp_, result_, scratch_, sum_;
};
}

#include "kernel_operator.h"

namespace {
using namespace AscendC;
constexpr uint32_t kHeads = 16;
constexpr uint32_t kDim = 128;
constexpr uint32_t kRows = 16;
constexpr uint32_t kStateTile = kRows * kDim;
constexpr uint32_t kInputs = 3 * kDim + kHeads;

class GdnKernel {
 public:
  __aicore__ inline void Init(GM_ADDR query, GM_ADDR key, GM_ADDR value,
      GM_ADDR beta, GM_ADDR state, GM_ADDR lengths, GM_ADDR g,
      GM_ADDR out, GM_ADDR final_state, uint32_t tokens, uint32_t has_g, float scale) {
    tokens_ = tokens;
    has_g_ = has_g;
    scale_ = scale;
    head_ = GetBlockIdx();
    q_.SetGlobalBuffer((__gm__ half*)query);
    k_.SetGlobalBuffer((__gm__ half*)key);
    v_.SetGlobalBuffer((__gm__ half*)value);
    beta_.SetGlobalBuffer((__gm__ half*)beta);
    state_.SetGlobalBuffer((__gm__ half*)state);
    lengths_.SetGlobalBuffer((__gm__ int32_t*)lengths);
    if (has_g_) g_.SetGlobalBuffer((__gm__ float*)g);
    out_.SetGlobalBuffer((__gm__ half*)out);
    final_.SetGlobalBuffer((__gm__ half*)final_state);
    pipe_.InitBuffer(input_half_, kInputs * sizeof(half));
    pipe_.InitBuffer(input_float_, kInputs * sizeof(float));
    pipe_.InitBuffer(g_float_, kHeads * sizeof(float));
    pipe_.InitBuffer(state_half_, kStateTile * sizeof(half));
    pipe_.InitBuffer(state_float_, kStateTile * sizeof(float));
    pipe_.InitBuffer(temp_, kDim * sizeof(float));
    pipe_.InitBuffer(scratch_, kDim * sizeof(float));
    pipe_.InitBuffer(sum_, 32);
    pipe_.InitBuffer(out_float_, kRows * sizeof(float));
    pipe_.InitBuffer(out_half_, kRows * sizeof(half));
  }

  __aicore__ inline void Run() {
    // B=1. The runtime contract requires 0 <= length <= tokens.
    // The host/preceding graph can overwrite a reused sequence-length buffer.
    DataCacheCleanAndInvalid<int32_t, CacheLine::ENTIRE_DATA_CACHE>(lengths_);
    const int32_t active = lengths_.GetValue(0);
    for (uint32_t row_start = 0; row_start < kDim; row_start += kRows) {
      const uint32_t state_offset = (head_ * kDim + row_start) * kDim;
      auto sh = state_half_.Get<half>();
      auto sf = state_float_.Get<float>();
      DataCopy(sh, state_[state_offset], kStateTile);
      Fence<HardEvent::MTE2_V>();
      Cast(sf, sh, RoundMode::CAST_NONE, kStateTile);
      PipeBarrier<PIPE_V>();
      for (uint32_t token = 0; token < tokens_; ++token) {
        if (static_cast<int32_t>(token) < active) {
          LoadToken(token);
          UpdateRows(row_start);
        } else {
          Duplicate(out_float_.Get<float>(), 0.0f, kRows);
        }
        StoreOutput(token, row_start);
      }
      Cast(sh, sf, RoundMode::CAST_RINT, kStateTile);
      Fence<HardEvent::V_MTE3>();
      DataCopy(final_[state_offset], sh, kStateTile);
      Fence<HardEvent::MTE3_MTE2>();
    }
  }

 private:
  template <HardEvent event>
  __aicore__ inline void Fence() {
    const auto id = pipe_.FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
  }

  __aicore__ inline void LoadToken(uint32_t token) {
    auto ih = input_half_.Get<half>();
    auto xf = input_float_.Get<float>();
    const uint32_t offset = (token * kHeads + head_) * kDim;
    DataCopy(ih, q_[offset], kDim);
    DataCopy(ih[kDim], k_[offset], kDim);
    DataCopy(ih[2 * kDim], v_[offset], kDim);
    DataCopy(ih[3 * kDim], beta_[token * kHeads], kHeads);
    if (has_g_) DataCopy(g_float_.Get<float>(), g_[token * kHeads], kHeads);
    Fence<HardEvent::MTE2_V>();
    Cast(xf, ih, RoundMode::CAST_NONE, kInputs);
    if (has_g_) Exp(g_float_.Get<float>(), g_float_.Get<float>(), kHeads);
    PipeBarrier<PIPE_V>();
    Muls(xf, xf, scale_, kDim);
    Fence<HardEvent::V_S>();
    beta_value_ = xf.GetValue(3 * kDim + head_);
    decay_ = has_g_ ? g_float_.Get<float>().GetValue(head_) : 1.0f;
  }

  __aicore__ inline float Dot(const LocalTensor<float>& a, const LocalTensor<float>& b) {
    Mul(temp_.Get<float>(), a, b, kDim);
    PipeBarrier<PIPE_V>();
    ReduceSum(sum_.Get<float>(), temp_.Get<float>(), scratch_.Get<float>(), kDim);
    Fence<HardEvent::V_S>();
    return sum_.Get<float>().GetValue(0);
  }

  __aicore__ inline void UpdateRows(uint32_t row_start) {
    auto sf = state_float_.Get<float>();
    auto xf = input_float_.Get<float>();
    auto tmp = temp_.Get<float>();
    Muls(sf, sf, decay_, kStateTile);
    PipeBarrier<PIPE_V>();
    for (uint32_t row = 0; row < kRows; ++row) {
      auto s = sf[row * kDim];
      const float prediction = Dot(s, xf[kDim]);
      const float delta = (xf.GetValue(2 * kDim + row_start + row) - prediction) * beta_value_;
      Muls(tmp, xf[kDim], delta, kDim);
      PipeBarrier<PIPE_V>();
      Add(s, s, tmp, kDim);
      PipeBarrier<PIPE_V>();
      out_float_.Get<float>().SetValue(row, Dot(s, xf));
    }
    Fence<HardEvent::S_V>();
  }

  __aicore__ inline void StoreOutput(uint32_t token, uint32_t row_start) {
    PipeBarrier<PIPE_V>();
    Cast(out_half_.Get<half>(), out_float_.Get<float>(), RoundMode::CAST_RINT, kRows);
    Fence<HardEvent::V_MTE3>();
    DataCopy(out_[(token * kHeads + head_) * kDim + row_start], out_half_.Get<half>(), kRows);
    Fence<HardEvent::MTE3_V>();
  }

  TPipe pipe_;
  TBuf<TPosition::VECCALC> input_half_, input_float_, g_float_, state_half_, state_float_;
  TBuf<TPosition::VECCALC> temp_, scratch_, sum_, out_float_, out_half_;
  GlobalTensor<half> q_, k_, v_, beta_, state_, out_, final_;
  GlobalTensor<float> g_;
  GlobalTensor<int32_t> lengths_;
  uint32_t tokens_, has_g_, head_;
  float scale_, beta_value_, decay_;
};
}  // namespace

extern "C" __global__ __aicore__ void chunk_gated_delta_rule(
    GM_ADDR query, GM_ADDR key, GM_ADDR value, GM_ADDR beta, GM_ADDR initial_state,
    GM_ADDR actual_seq_lengths, GM_ADDR g, GM_ADDR out, GM_ADDR final_state,
    GM_ADDR workspace, GM_ADDR tiling) {
  GET_TILING_DATA(data, tiling);
  GdnKernel kernel;
  kernel.Init(query, key, value, beta, initial_state, actual_seq_lengths, g,
              out, final_state, data.tokens, data.has_g, data.scale);
  kernel.Run();
}

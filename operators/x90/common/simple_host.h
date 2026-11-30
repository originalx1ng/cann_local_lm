#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "simple_tiling.h"

namespace x90_simple {
inline bool Positive(const gert::Shape* shape) {
  if (!shape || shape->GetDimNum() == 0) return false;
  int64_t count = 1;
  for (size_t i = 0; i < shape->GetDimNum(); ++i) {
    const auto d = shape->GetDim(i);
    if (d <= 0 || d > std::numeric_limits<int32_t>::max() / count) return false;
    count *= d;
  }
  return true;
}

template<int Kind>
ge::graphStatus Infer(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  auto* y = ctx->GetOutputShape(0);
  if (!Positive(x) || !y || (Kind != 0 && !ctx->GetAttrs())) return ge::GRAPH_FAILED;
  *y = *x;
  if (Kind == 3) {
    const auto* w = ctx->GetInputShape(1);
    const auto* b = ctx->GetInputShape(2);
    const auto* p = ctx->GetAttrs()->GetInt(0);
    if (x->GetDimNum() != 3 || !w || w->GetDimNum() != 3 ||
        w->GetDim(0) != x->GetDim(1) || w->GetDim(1) != 1 || w->GetDim(2) != 4 ||
        !p || (*p != 0 && *p != 3) || x->GetDim(2) + 2 * *p < 4 ||
        (b && (b->GetDimNum() != 1 || b->GetDim(0) != x->GetDim(1)))) return ge::GRAPH_FAILED;
    y->SetDim(2, x->GetDim(2) + 2 * *p - 3);
  }
  return Positive(y) ? ge::GRAPH_SUCCESS : ge::GRAPH_FAILED;
}

template<int Kind>
ge::graphStatus Type(gert::InferDataTypeContext* ctx) {
  const auto type = ctx->GetInputDataType(0);
  if (type != ge::DT_FLOAT16 && type != ge::DT_FLOAT) return ge::GRAPH_FAILED;
  if (Kind == 3) {
    const auto bias = ctx->GetInputDataType(2);
    if (ctx->GetInputDataType(1) != type || (bias != ge::DT_UNDEFINED && bias != type)) return ge::GRAPH_FAILED;
  }
  ctx->SetOutputDataType(0, type);
  return ge::GRAPH_SUCCESS;
}

template<int Kind>
ge::graphStatus Tile(gert::TilingContext* ctx) {
  const auto* storage = ctx->GetInputShape(0);
  if (!storage || !Positive(&storage->GetStorageShape()) || (Kind != 0 && !ctx->GetAttrs())) return ge::GRAPH_FAILED;
  const auto& x = storage->GetStorageShape();
  optiling::X90SimpleTilingData t;
  t.set_total(x.GetShapeSize()); t.set_width(1); t.set_inner(1);
  t.set_length(1); t.set_channels(1); t.set_padding(0); t.set_has_bias(0);
  t.set_beta(1.f); t.set_threshold(20.f); t.set_eps(1e-6f);
  if (Kind == 1) {
    const auto* b = ctx->GetAttrs()->GetFloat(0);
    const auto* h = ctx->GetAttrs()->GetFloat(1);
    if (!b || !h || !std::isfinite(*b) || *b <= 0 || !std::isfinite(*h)) return ge::GRAPH_FAILED;
    t.set_beta(*b); t.set_threshold(*h);
  }
  if (Kind == 2) {
    const auto* a = ctx->GetAttrs()->GetInt(0);
    const auto* e = ctx->GetAttrs()->GetFloat(1);
    const int64_t rank = x.GetDimNum();
    if (!a || !e || *a < -rank || *a >= rank || !std::isfinite(*e) || *e <= 0) return ge::GRAPH_FAILED;
    const int64_t axis = *a < 0 ? *a + rank : *a;
    if (x.GetDim(axis) > 256) return ge::GRAPH_FAILED;
    uint32_t inner = 1;
    for (int64_t i = axis + 1; i < rank; ++i) inner *= x.GetDim(i);
    t.set_width(x.GetDim(axis)); t.set_inner(inner); t.set_eps(*e);
  }
  if (Kind == 3) {
    const auto* p = ctx->GetAttrs()->GetInt(0);
    if (x.GetDimNum() != 3 || !p || (*p != 0 && *p != 3)) return ge::GRAPH_FAILED;
    const auto length = x.GetDim(2), channels = x.GetDim(1);
    if (length + 2 * *p < 4) return ge::GRAPH_FAILED;
    const auto output_size = x.GetDim(0) * channels * (length + 2 * *p - 3);
    if (output_size > std::numeric_limits<int32_t>::max()) return ge::GRAPH_FAILED;
    t.set_length(length); t.set_channels(channels); t.set_padding(*p);
    t.set_total(output_size);
    t.set_has_bias(ctx->GetInputShape(2) != nullptr);
  }
  ctx->SetBlockDim(Kind == 2 ? 1 : 16);
  t.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
  ctx->GetRawTilingData()->SetDataSize(t.GetDataSize());
  ctx->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}

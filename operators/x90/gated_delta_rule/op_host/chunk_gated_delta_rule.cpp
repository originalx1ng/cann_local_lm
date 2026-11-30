#include <array>
#include <cmath>
#include <initializer_list>
#include "register/op_def_registry.h"
#include "gdn_tiling.h"

namespace {
bool Matches(const gert::Shape* shape, std::initializer_list<int64_t> dims) {
  if (shape == nullptr || shape->GetDimNum() != dims.size()) return false;
  size_t index = 0;
  for (const auto dim : dims) {
    if (shape->GetDim(index++) != dim) return false;
  }
  return true;
}

bool ValidShapes(const std::array<const gert::Shape*, 7>& s) {
  if (s[0] == nullptr || s[0]->GetDimNum() != 3) return false;
  const auto tokens = s[0]->GetDim(0);
  if (tokens != 1 && tokens != 64) return false;
  return Matches(s[0], {tokens, 16, 128}) && Matches(s[1], {tokens, 16, 128}) &&
      Matches(s[2], {tokens, 16, 128}) && Matches(s[3], {tokens, 16}) &&
      Matches(s[4], {1, 16, 128, 128}) && Matches(s[5], {1}) &&
      (s[6] == nullptr || Matches(s[6], {tokens, 16}));
}
}  // namespace

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* ctx) {
  std::array<const gert::Shape*, 7> shapes{};
  for (size_t i = 0; i < shapes.size(); ++i) {
    const auto* storage = ctx->GetInputShape(i);
    shapes[i] = storage ? &storage->GetStorageShape() : nullptr;
  }
  if (!ValidShapes(shapes) || ctx->GetAttrs() == nullptr) return ge::GRAPH_FAILED;
  const auto* scale = ctx->GetAttrs()->GetFloat(0);
  if (scale == nullptr || !std::isfinite(*scale)) return ge::GRAPH_FAILED;
  GdnTilingData data;
  data.set_tokens(static_cast<uint32_t>(shapes[0]->GetDim(0)));
  data.set_has_g(shapes[6] != nullptr);
  data.set_scale(*scale);
  ctx->SetBlockDim(16);
  data.SaveToBuffer(ctx->GetRawTilingData()->GetData(), ctx->GetRawTilingData()->GetCapacity());
  ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
  ctx->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* ctx) {
  std::array<const gert::Shape*, 7> shapes{};
  for (size_t i = 0; i < shapes.size(); ++i) shapes[i] = ctx->GetInputShape(i);
  if (!ValidShapes(shapes) || !ctx->GetOutputShape(0) || !ctx->GetOutputShape(1)) {
    return ge::GRAPH_FAILED;
  }
  *ctx->GetOutputShape(0) = *shapes[2];
  *ctx->GetOutputShape(1) = *shapes[4];
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferType(gert::InferDataTypeContext* ctx) {
  for (size_t i = 0; i < 5; ++i) {
    if (ctx->GetInputDataType(i) != ge::DT_FLOAT16) return ge::GRAPH_FAILED;
  }
  if (ctx->GetInputDataType(5) != ge::DT_INT32) return ge::GRAPH_FAILED;
  const auto g_type = ctx->GetInputDataType(6);
  if (g_type != ge::DT_FLOAT && g_type != ge::DT_UNDEFINED) return ge::GRAPH_FAILED;
  ctx->SetOutputDataType(0, ge::DT_FLOAT16);
  ctx->SetOutputDataType(1, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}

class ChunkGatedDeltaRule : public OpDef {
 public:
  explicit ChunkGatedDeltaRule(const char* name) : OpDef(name) {
    for (const char* input : {"query", "key", "value", "beta", "initial_state"}) {
      this->Input(input).ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
          .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    }
    this->Input("actual_seq_lengths").ParamType(REQUIRED).DataType({ge::DT_INT32})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("g").ParamType(OPTIONAL).DataType({ge::DT_FLOAT})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    for (const char* output : {"out", "final_state"}) {
      this->Output(output).ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
          .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    }
    this->Attr("scale_value").AttrType(OPTIONAL).Float(1.0f);
    this->SetInferShape(InferShape).SetInferDataType(InferType);
    this->AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
  }
};
OP_ADD(ChunkGatedDeltaRule);
}  // namespace ops

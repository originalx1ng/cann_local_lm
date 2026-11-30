#include <cstdint>
#include <limits>
#include "register/op_def_registry.h"
#include "x90_add_tiling.h"

namespace optiling {
static ge::graphStatus Tile(gert::TilingContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  const auto* y = ctx->GetInputShape(1);
  if (x == nullptr || y == nullptr ||
      x->GetStorageShape() != y->GetStorageShape()) {
    return ge::GRAPH_FAILED;
  }
  const int64_t size = x->GetStorageShape().GetShapeSize();
  // A deliberately narrow smoke-test contract: no broadcast or DMA tail padding.
  if (size <= 0 || size % 16 != 0 ||
      size > std::numeric_limits<uint32_t>::max()) {
    return ge::GRAPH_FAILED;
  }
  X90AddTilingData data;
  data.set_total_length(static_cast<uint32_t>(size));
  ctx->SetBlockDim(1);
  data.SaveToBuffer(ctx->GetRawTilingData()->GetData(),
                    ctx->GetRawTilingData()->GetCapacity());
  ctx->GetRawTilingData()->SetDataSize(data.GetDataSize());
  ctx->GetWorkspaceSizes(1)[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* ctx) {
  const auto* x = ctx->GetInputShape(0);
  const auto* y = ctx->GetInputShape(1);
  auto* z = ctx->GetOutputShape(0);
  if (x == nullptr || y == nullptr || z == nullptr || *x != *y) {
    return ge::GRAPH_FAILED;
  }
  *z = *x;
  return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferType(gert::InferDataTypeContext* ctx) {
  if (ctx->GetInputDataType(0) != ge::DT_FLOAT16 ||
      ctx->GetInputDataType(1) != ge::DT_FLOAT16) {
    return ge::GRAPH_FAILED;
  }
  ctx->SetOutputDataType(0, ge::DT_FLOAT16);
  return ge::GRAPH_SUCCESS;
}

class X90Add : public OpDef {
 public:
  explicit X90Add(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Input("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->Output("z").ParamType(REQUIRED).DataType({ge::DT_FLOAT16})
        .Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
    this->SetInferShape(InferShape).SetInferDataType(InferType);
    this->AICore().SetTiling(optiling::Tile).AddConfig("kirinx90");
  }
};
OP_ADD(X90Add);
}  // namespace ops

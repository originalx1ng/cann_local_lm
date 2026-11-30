#include "simple_host.h"
namespace optiling {
REGISTER_TILING_DATA_CLASS(X90Swish, X90SimpleTilingData)
}
namespace ops {
class X90Swish : public OpDef {
 public:
  explicit X90Swish(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

    this->SetInferShape(x90_simple::Infer<0>).SetInferDataType(x90_simple::Type<0>);
    this->AICore().SetTiling(x90_simple::Tile<0>).AddConfig("kirinx90");
  }
};
OP_ADD(X90Swish);
}

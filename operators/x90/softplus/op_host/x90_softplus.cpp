#include "simple_host.h"
namespace optiling {
REGISTER_TILING_DATA_CLASS(X90Softplus, X90SimpleTilingData)
}
namespace ops {
class X90Softplus : public OpDef {
 public:
  explicit X90Softplus(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("beta").AttrType(OPTIONAL).Float(1.f);
    this->Attr("threshold").AttrType(OPTIONAL).Float(20.f);
    this->SetInferShape(x90_simple::Infer<1>).SetInferDataType(x90_simple::Type<1>);
    this->AICore().SetTiling(x90_simple::Tile<1>).AddConfig("kirinx90");
  }
};
OP_ADD(X90Softplus);
}

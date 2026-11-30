#include "simple_host.h"
namespace optiling {
REGISTER_TILING_DATA_CLASS(X90DepthwiseConv1D, X90SimpleTilingData)
}
namespace ops {
class X90DepthwiseConv1D : public OpDef {
 public:
  explicit X90DepthwiseConv1D(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("weight").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Input("bias").ParamType(OPTIONAL).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("padding").AttrType(OPTIONAL).Int(0);
    this->SetInferShape(x90_simple::Infer<3>).SetInferDataType(x90_simple::Type<3>);
    this->AICore().SetTiling(x90_simple::Tile<3>).AddConfig("kirinx90");
  }
};
OP_ADD(X90DepthwiseConv1D);
}

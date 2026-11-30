#include "simple_host.h"
namespace optiling {
REGISTER_TILING_DATA_CLASS(X90L2Normalize, X90SimpleTilingData)
}
namespace ops {
class X90L2Normalize : public OpDef {
 public:
  explicit X90L2Normalize(const char* name) : OpDef(name) {
    this->Input("x").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Output("y").ParamType(REQUIRED).DataType({ge::DT_FLOAT16, ge::DT_FLOAT}).Format({ge::FORMAT_ND, ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
    this->Attr("axis").AttrType(OPTIONAL).Int(-1);
    this->Attr("eps").AttrType(OPTIONAL).Float(1e-6f);
    this->SetInferShape(x90_simple::Infer<2>).SetInferDataType(x90_simple::Type<2>);
    this->AICore().SetTiling(x90_simple::Tile<2>).AddConfig("kirinx90");
  }
};
OP_ADD(X90L2Normalize);
}

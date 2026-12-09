#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <vector>
#include "ge/ge_ir_build.h"
#include "graph/graph.h"
#include "graph/operator_factory.h"
#include "op_proto.h"

int main(int argc, char** argv) {
  if (argc != 2 || std::filesystem::exists("onlinec")) {
    std::cerr << "Usage: compile_add OUTPUT_PREFIX (run in a fresh directory)\n";
    return 2;
  }
  std::map<ge::AscendString, ge::AscendString> options{
      {"ge.socVersion", "KirinX90"}};
  if (ge::aclgrphBuildInitialize(options) != ge::GRAPH_SUCCESS) return 3;
  auto x = ge::OperatorFactory::CreateOperator("x", "Data");
  auto y = ge::OperatorFactory::CreateOperator("y", "Data");
  ge::TensorDesc desc(ge::Shape({8, 2048}), ge::FORMAT_ND, ge::DT_FLOAT16);
  x.SetAttr("index", int64_t{0});
  y.SetAttr("index", int64_t{1});
  for (auto* input : {&x, &y}) {
    input->UpdateInputDesc("x", desc);
    input->UpdateOutputDesc("y", desc);
  }
  auto add = ge::op::X90Add("add");
  add.set_input_x(x).set_input_y(y);
  add.update_input_desc_x(desc);
  add.update_input_desc_y(desc);
  add.update_output_desc_z(desc);
  ge::Graph graph("x90_add_smoke");
  std::vector<ge::Operator> inputs{x, y};
  std::vector<ge::Operator> outputs{add};
  graph.SetInputs(inputs).SetOutputs(outputs);
  std::map<ge::AscendString, ge::AscendString> build_options{{"input_format", "ND"}};
  ge::ModelBufferData model;
  auto status = ge::aclgrphBuildModel(graph, build_options, model);
  if (status == ge::GRAPH_SUCCESS) {
    if (std::filesystem::exists("onlinec")) {
      std::filesystem::rename("onlinec", std::string(argv[1]) + ".omc");
    } else {
      status = ge::aclgrphSaveModel(argv[1], model);
    }
  }
  ge::aclgrphBuildFinalize();
  CANN_LM_DEBUG_ONLY(std::cout << "X90Add graph compilation status=" << status << std::endl;)
  // CANN mobile graph objects can outlive libraries destroyed during finalize.
  std::quick_exit(status == ge::GRAPH_SUCCESS ? 0 : 1);
}

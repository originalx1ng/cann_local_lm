#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "ge/ge_ir_build.h"
#include "graph/graph.h"
#include "graph/operator_factory.h"
#include "op_proto.h"

int main(int argc, char** argv) {
  if (argc < 4 || argc > 5 || (argc == 5 && std::string(argv[4]) != "no-g") ||
      std::filesystem::exists("onlinec")) {
    std::cerr << "Usage: compile_gdn OUTPUT_PREFIX TOKENS SCALE [no-g] (fresh directory)\n";
    return 2;
  }
  const int64_t tokens = std::stoll(argv[2]);
  const float scale = std::stof(argv[3]);
  const bool has_g = argc == 4;
  std::map<ge::AscendString, ge::AscendString> options{{"ge.socVersion", "KirinX90"}};
  const auto initialized = ge::aclgrphBuildInitialize(options);
  if (initialized != ge::GRAPH_SUCCESS) {
    std::cerr << "GE initialization failed: " << initialized << std::endl;
    return 3;
  }
  const std::vector<const char*> names{
      "query", "key", "value", "beta", "initial_state", "actual_seq_lengths", "g"};
  const std::vector<std::vector<int64_t>> shapes{
      {tokens, 16, 128}, {tokens, 16, 128}, {tokens, 16, 128}, {tokens, 16},
      {1, 16, 128, 128}, {1}, {tokens, 16}};
  auto op = ge::op::ChunkGatedDeltaRule("gdn");
  op.set_attr_scale_value(scale);
  std::vector<ge::Operator> inputs;
  for (size_t i = 0; i < (has_g ? 7U : 6U); ++i) {
    auto input = ge::OperatorFactory::CreateOperator(names[i], "Data");
    input.SetAttr("index", static_cast<int64_t>(i));
    const auto dtype = i == 5 ? ge::DT_INT32 : i == 6 ? ge::DT_FLOAT : ge::DT_FLOAT16;
    ge::TensorDesc desc(ge::Shape(shapes[i]), ge::FORMAT_ND, dtype);
    input.UpdateInputDesc("x", desc);
    input.UpdateOutputDesc("y", desc);
    op.SetInput(names[i], input);
    op.UpdateInputDesc(names[i], desc);
    inputs.push_back(input);
  }
  op.UpdateOutputDesc("out", ge::TensorDesc(ge::Shape(shapes[2]), ge::FORMAT_ND, ge::DT_FLOAT16));
  op.UpdateOutputDesc("final_state", ge::TensorDesc(ge::Shape(shapes[4]), ge::FORMAT_ND, ge::DT_FLOAT16));
  ge::Graph graph("x90_gdn");
  std::vector<ge::Operator> outputs{op};
  graph.SetInputs(inputs).SetOutputs(outputs);
  ge::ModelBufferData model;
  std::map<ge::AscendString, ge::AscendString> build_options{{"input_format", "ND"}};
  auto status = ge::aclgrphBuildModel(graph, build_options, model);
  if (status == ge::GRAPH_SUCCESS) {
    if (std::filesystem::exists("onlinec")) {
      std::filesystem::rename("onlinec", std::string(argv[1]) + ".omc");
    } else {
      status = ge::aclgrphSaveModel(argv[1], model);
    }
  }
  ge::aclgrphBuildFinalize();
  CANN_LM_DEBUG_ONLY(std::cout << "GDN T=" << tokens << " scale=" << scale << " g=" << has_g
            << " graph compilation status=" << status << std::endl;)
  if (status != ge::GRAPH_SUCCESS) std::cerr << "GDN graph compilation status=" << status << std::endl;
  std::quick_exit(status == ge::GRAPH_SUCCESS ? 0 : 1);
}

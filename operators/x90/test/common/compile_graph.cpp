#include "../../../../cann_local_lm/engine/utils/debug_config.h"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <vector>
#include "ge/ge_ir_build.h"
#include "graph/graph.h"
#include "op_proto.h"

int main(int argc, char** argv) {
  if (argc != 3 || std::filesystem::exists("onlinec")) {
    std::cerr << "Usage: compile_graph MODEL.pb OUTPUT_PREFIX (fresh directory)\n";
    return 2;
  }
  std::ifstream stream(argv[1], std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(stream)), {});
  if (bytes.empty()) return 2;
  std::map<ge::AscendString, ge::AscendString> options{
      {"ge.socVersion", "KirinX90"}, {"ge.exec.precision_mode", "must_keep_origin_dtype"},
      {"ge.op_compiler_cache_mode", "disable"}};
  if (const auto* fusion = std::getenv("GE_FUSION_SWITCH_FILE")) {
    options.emplace("ge.fusionSwitchFile", fusion);
  }
  if (ge::aclgrphBuildInitialize(options) != ge::GRAPH_SUCCESS) return 3;
  ge::Graph graph("x90_operators");
  auto status = graph.LoadFromSerializedModelArray(bytes.data(), bytes.size());
  if (status == ge::GRAPH_SUCCESS) {
    ge::ModelBufferData model;
    std::map<ge::AscendString, ge::AscendString> build_options{{"input_format", "ND"}};
    status = ge::aclgrphBuildModel(graph, build_options, model);
    if (status == ge::GRAPH_SUCCESS) {
      if (std::filesystem::exists("onlinec")) {
        std::filesystem::rename("onlinec", std::string(argv[2]) + ".omc");
      } else {
        status = ge::aclgrphSaveModel(argv[2], model);
      }
    }
  }
  ge::aclgrphBuildFinalize();
  CANN_LM_DEBUG_ONLY(std::cout << "GE graph compilation status=" << status << std::endl;)
  if (status != ge::GRAPH_SUCCESS) std::cerr << "GE graph compilation status=" << status << std::endl;
  std::quick_exit(status == ge::GRAPH_SUCCESS ? 0 : 1);
}

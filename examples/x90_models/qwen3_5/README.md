# Qwen3.5-0.8B / KirinX90 整图运行

本目录用于在五类自定义算子基础上验证完整文本模型。固定形状：batch=1、prefill=64、decode=1、KV=2048；FP16 权重及状态，GDN gate 保留 FP32。图、权重、签名二进制和原始日志放入被 Git 忽略的 `output/`，不提交模型权重。

首次使用请先看 [从新代码仓运行 Qwen3.5](QUICKSTART.md)，包含现成运行包与源码重建两条路径。

## 文件

| 文件 | 用途 |
|---|---|
| `download.py`、`source-manifest.json` | 按保存的来源版本和 SHA-256 下载到 `output/hf/`；`--verify-only` 只核验 |
| `export.sh` | 从 HF 本地权重导出完整 prefill/decode EPAIR |
| `compile.sh` | 加载 GDN 与四算子 vendor，依次编译 decode/prefill |
| `audit_omc.py` | 审计 atc 解析出的最终任务引擎及状态输入名，拒绝 AICPU 回退和接口缺失 |
| `check_graph_compat.py` | 导出 Sigmoid/split/chunk 替代小图及 CPU 参考数据 |
| `check_first_layer.py` | 捕获、导出和比较第一层中间张量，定位整图数值误差 |
| `probe_load.cpp` | 独立 NNRT buffer/cache 加载诊断，不分配推理输入 |
| `prepare_runtime.py` | 从真实 host embedding 元数据生成 FP16 引擎配置和测试提示词 |
| `cpu_reference.py` | 同一提示词的原生 PyTorch FP16 贪心生成参考 |
| `compare_device.py` | 核对生成状态、tokenizer、同步 token 和逐步 logits |
| `pack_runtime.py` | 生成 HiShell 运行包，设置二进制/脚本的执行权限 |
| `reports/` | 小体积验收记录，明确区分编译成功和真机生成成功 |
| `analyze_dialogue.py`、`plot_memory_composition.py`、`report.py` | Qwen 专用的状态、缓存校验及分析，通过公共 `profiling/analyze.py` 调用 |

原始模型、编译结果和运行包均在 `output/`；历史与新 trace 统一在 `output/trace/<任务>/`。原外层 Qwen 工程及原 Gemma VM 输出中的 Qwen 文件已归并到这里；旧编译探针和采集器保存在 `output/archive/`。公共依赖见 [tools/](../tools/README.md)，可选编译虚拟机见 [vm/](../vm/README.md)。

## 构建与打包

先按 [GDN](../../../operators/x90/test/gated_delta_rule/README.md) 和 [四算子](../../../operators/x90/test/common/README.md) 构建 vendor 及生产 `cann_lm_compile`。编译器目录须包含配套的注册插件和运行时库；使用当前分支编译器，其 X90 配置保持原始 dtype 并禁用旧内核编译缓存。Python 环境需包含匹配 CANN 的 torch/torchair/torch_delegate。脚本使用 LF 换行。

```bash
export CONVERTER_PYTHON=/path/to/converter/venv/bin/python
bash examples/x90_models/qwen3_5/export.sh "$CANN" "$HF_MODEL" "$NEW_MODEL_DIR"
bash examples/x90_models/qwen3_5/compile.sh "$CANN" "$COMPILER" "$NEW_MODEL_DIR" "$GDN_OPP" "$SIMPLE_OPP"
```

两个脚本拒绝覆盖已有导出/编译目录。完整构建日志保存在各 phase 的 `build.log`。向独立 runtime 目录复制 `model.json`、`host_weights_info.json`、`host_weights_0.bin`、`tokenizer.json`，以及每个 phase 的 `.omc` 和完整 `weight/` 目录。除了 `meta.json` 与 `delegate_graph_weight_combined`，移动端 OMC 还需要同次编译产出的 `weight_0.weight` 和 `SubGraph_*.weight`；这些文件未列入 GE 的 FileConstant 索引，不能仅根据该索引打包。

编译脚本还调用 SDK 的 `atc --mode=1`，写入 `om-dump.json` 和 `om-audit.json`。首次整图虽生成 OMC，但 `Sigmoid`/`SplitV` 共 48 个节点回退到 AICPU，导致设备无法创建 executor。新的 X90 转换器使用原生 `ForeachSigmoid` 和静态切片，卷积状态 Gather 的固定偏移也直接导出为常量，避免 `Range` 回退。审计须通过才能继续部署。审计通过仍不能替代真机验收。

使用 `cann_local_lm/engine/ohos` 构建当前分支的 `libcann_lm_engine.so`，编译 `examples/test_engine/bbit/bbit.cpp` 并链接该库；随包提供 SDK 的 `libc++_shared.so`。三个 ELF 文件都需使用当前设备支持的签名工具签名，然后复制至 runtime 根目录。

```bash
python examples/x90_models/qwen3_5/prepare_runtime.py \
  --hf "$HF_MODEL" --runtime "$RUNTIME" \
  --device-root /storage/Users/currentUser/Documents/Qwen35-CANN-X90
PYTHONPATH=. python examples/x90_models/qwen3_5/cpu_reference.py \
  --hf "$HF_MODEL" --cases "$RUNTIME/cases.json" --output "$OUTPUT/cpu-reference.json"
python examples/x90_models/qwen3_5/pack_runtime.py \
  --runtime "$RUNTIME" --archive "$OUTPUT/qwen35-runtime.tar" --name Qwen35-CANN-X90
```

`--name` 必须和 `--device-root` 的目录名一致。模型配置直接使用导出的 FP16 embedding 表，不套用 Gemma 的量化或 token identity 配置。提示词由模型自己的 chat template 生成，关闭 thinking，分别覆盖完整 64-token 块、17-token 中文短输入和 117-token 跨块输入；输出限制为 16 token。

`embedding_scale_type` 可设为 `none`，但引擎配置解析器要求 `token_identity_scale_type` 为 `fp16`/`fp32` 或缺省，即使 Qwen 图没有 identity 工位也不能填 `none`。`prepare_runtime.py` 使用合法的 `fp16` 占位，实际是否读取由图工位决定。

## 真机验收

2026-12-01 的 `native-v6` 已在 X90 生成正确中英文：64-token 完整块、17-token 短输入，以及 117-token 跨块输入，均取得与 CPU 一致的 16-token 贪心结果。跨块用例另外进行了三次独立进程复测，六次同步/异步生成全部匹配 CPU，每次同步/异步 logits 也逐元素一致。两个 OMC 均通过接口审计，无 AICPU 回退。

**稳定性验收仍未通过。** 首次跨块同步运行曾重复一次 `designed`：decode 第 5 步（从 0 计数）的整段 logits 与第 4 步逐字节相同。该步与正确异步运行的 41 个已 dump 输入、36 个线性状态输出均一致；KV 当时未 dump，因此尚不能确定具体故障组件。三次复测没有重现，不能据此认定问题已修复。原始失败、成功复测及诊断证据分别保留，详见 [当日验收记录](reports/2026-12-01.json)。当前运行包仅代表可复现的功能验证版本。

通过 hdc 将 tar 传到已解锁设备的 HiShell Documents。设备系统 shell 与 HiShell 的文件命名空间不同，hdc 可经 `/proc/<HiShell PID>/root/storage/Users/currentUser/Documents/` 访问该目录。必须在 HiShell 执行解包和签名 ELF，系统 shell 的执行权限不等同于 HiShell。

```sh
cd /storage/Users/currentUser/Documents
tar xf qwen35-runtime.tar
sh Qwen35-CANN-X90/run_full64.sh
sh Qwen35-CANN-X90/run_short.sh
sh Qwen35-CANN-X90/run_multi.sh
```

读取 `run_*.log`、`run_*.exit` 和 `dumps_*`。**bbit exit=0 本身不代表生成正确**：其 ABI 测试允许部分 Generate 失败状态。必须同时确认模型成功加载、Generate 返回 SUCCESS、输出非空且无 NaN，并核对 tokenizer IDs、首次 logits 和后续 decode token。bbit 还会对首条提示词执行异步生成，应核对同步/异步结果一致。

CPU 参考用于对照，不宣称跨 CPU/NPU 浮点计算逐位一致。调试 dump 包含线性状态，可能占用较多磁盘；日常使用可关闭 `CANN_LM_DEBUG_DUMP_TENSORS`。

`cpu_reference.py --logits-dir "$OUTPUT/cpu-logits"` 可额外保存每次前向最后一行的 FP32 logits；原生生成会多计算最后一个已生成 token 的下一步 logits，比较时只取实际生成所用的前 N 组。

取回 `run_*.log`、`run_*.exit`、`dumps_*/prefill_tokenizer_ids.bin` 和 logits 输出后可执行：

```bash
python examples/x90_models/qwen3_5/compare_device.py \
  --device-results "$DEVICE_RESULTS" --reference "$OUTPUT/cpu-reference.json" \
  --cpu-logits "$OUTPUT/cpu-logits" --output "$OUTPUT/device-comparison.json"
```

比较脚本从输出尺寸定位 logits（本模型为 248320 个 FP16 值），要求同步生成的 16 个贪心 token 与 CPU 一致，另记录每步最大绝对误差、RMSE 和余弦相似度。如果 token 已分歧，后续 logits 误差同时包含不同输入历史的影响。

## 第一层数值诊断

完整模型返回 status 0 仍可能输出错误文本。第一层诊断固定为 Qwen3.5-0.8B、batch=1、64 个有效 token、零初始状态，接收真机 dump 的同一份 embedding。它将投影、卷积、归一化、GDN、门控和 MLP 的 22 组中间值合并为一个 FP16 输出，不包含完整模型的生成逻辑。

```bash
PYTHONPATH=. python examples/x90_models/qwen3_5/check_first_layer.py capture "$DIAGNOSTIC" \
  --hf "$HF_MODEL" --input "$DUMPS/prefill_in_0_embeddings.bin"
PYTHONPATH="$PWD/torch_delegate:$PWD" python examples/x90_models/qwen3_5/check_first_layer.py export "$DIAGNOSTIC"
```

使用相同 vendor 和生产编译器编译 `export/ep_json_with_ascend_ir.json`，权重索引为 `export/weight_info.json`，graph name 为 `single`。此诊断设置 `GE_EXTERNAL_WEIGHT=0`，输出 OMC 内嵌权重，可直接通过 `run_graph MODEL.omc DATA_DIR RESULT_DIR float16 131072 5775360` 运行。取回 `output.bin` 后：

```bash
PYTHONPATH=. python examples/x90_models/qwen3_5/check_first_layer.py compare "$DIAGNOSTIC" \
  --actual "$RESULT/output.bin" --report "$OUTPUT/first-layer-comparison.json"
```

2026-12-01 实测中，非对齐宽度的内置 `ConcatD` 和 `StridedSlice` 是第一处大误差来源。X90 转换器现在对这些拼接先移动到轴 0，再连续拼接并恢复维度；非对齐静态切片改用 `GatherV2`。最小复现修复后逐元素一致，第一层隐藏状态的余弦相似度由 `0.69827` 提升至 `0.9999929`。此结论不等同于完整模型已经通过验收，仍须运行上述三种提示词比较。

## 短输入状态修复

原图虽然通过 OMC 编译，但固定推进全部 64 步，且卷积状态取补齐块末尾。17-token 复现实验中，有效输出误差仅 `5.96e-8`，下一步 decode 最大绝对误差却达 `0.4506`。现在从 host 现有 `output_pos` 计算有效长度，GDN 仅推进有效 token，卷积状态按有效末位置动态 Gather。必须重新导出编译旧图。回归覆盖短于卷积窗口、带非零历史状态、不同 batch 长度、后续多步 decode 和导出后的动态长度；不新增图输入。

## 混合注意力输入接口

PyTorch 自动命名的 `past_key_values_0_0` 使用紧凑列表序号，但引擎要求实际层号（本模型 full attention 为 3、7、11、15、19、23）。导出器通过 wrapper 的 `export_input_name_map()` 在 TorchAir 优化后统一重命名 FX 输入、graph signature、序列化张量表和 GE 连接引用；线性状态同时命名为 `conv_state_in_layer_<实际层号>` 和 `rstate_in_layer_<实际层号>`。否则引擎会拒绝 KV 绑定，无法识别线性状态，并可能把最后一个 recurrent 输出误判为普通输出后截断形状。修正名称即可使用现有引擎的状态池与形状保护。重命名不能提前到 TorchAir 优化之前，否则分解阶段可能恢复原始调用参数名；最终 OMC 审计会再次核对完整状态接口。

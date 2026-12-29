# cann-local-lm

简体中文 | [English](README_en.md)

## 本仓库来源与新增支持

本仓库基于华为 CANN 社区的 [cann/cann-local-lm](https://gitcode.com/cann/cann-local-lm) 进行开发。

| 项目 | 记录 |
|---|---|
| 首次拉取时间 | **2026-11-30 15:20:45，北京时间（UTC+8）**，以本地 Git reflog 的 `clone` 记录为准 |
| 上游基线提交 | `f57cfb2d25e66c471772287b7b6914d6751a7005` |
| 本仓库 | [originalx1ng/cann_local_lm](https://github.com/originalx1ng/cann_local_lm) |
| 当前开发分支 | `feat/x90-operators` |

在上游已有 Gemma4 支持和 Qwen3.5 模型代码的基础上，本分支**新增 Qwen3.5-0.8B 在 KirinX90 / 鸿蒙 PC 上的文本生成适配**，包括 Gated Delta Rule（GDN）、Swish、Softplus、L2Normalize、kernel=4 的逐通道 Conv1D 五类自定义算子，以及整图转换、状态更新、编译、打包和 CPU / 真机对比工具。

截至 2026-12-01，Qwen3.5-0.8B 已完成短输入、完整 prefill 块和跨块输入的 16-token 功能验证；**稳定性验收仍未通过**，曾出现一次 logits 停滞导致的重复输出，复测未重现但尚未定位。当前支持范围和证据见 [模型验收说明](examples/x90_models/qwen3_5/README.md)。以上日期记录的是本仓库的来源基线，不表示持续同步上游最新提交。

## 🔥 Latest News

- [2026/12，本分支] Qwen3.5-0.8B 已完成 KirinX90 文本生成的功能验证。新仓库运行步骤见 [Qwen3.5 Quickstart](examples/x90_models/qwen3_5/QUICKSTART.md)，已知稳定性问题及真机结果见 [验收说明](examples/x90_models/qwen3_5/README.md)。
- [2026/12] **ExecuTorch-NPU（昇腾 ExecuTorch 生态入口）能力齐套**：基于 ExecuTorch 1.5.0 提供 Ascend AOT Backend（PyTorch → PTE/PTD → AscendCL/NPU），覆盖通用模型、纯文本大模型（Qwen3.5 / Gemma4 英文 MMLU 全量验证）、**DFlash 投机推理**（Gemma4 / Qwen3.5）以及**多模态全链推理**（单图、音频、多图与视频，manifest 驱动归一单 PTE + `mm_session` C++ Runner + OCRBench/MMMU/CoVoST/MVBench 设备端验收），详见 [ExecuTorch-NPU](executorch_npu/README.md)。
- [2026/10] converter当前能力：HuggingFace模型 → epair导出（torch.export + FX→GE转换 + 权重分离），支持W4A8量化（GPTQ离线 + 运行时激活动态量化）。引擎当前能力：三层推理引擎架构，支持KV Cache管理、异步流式推理、多轮续接、请求取消，适配Kirin平台，提供C++ API以及python API入口。

## 🚀 概述

`cann-local-lm` 是基于 CANN 的端侧与轻量化大模型部署仓库，面向端侧设备与昇腾 NPU 提供模型转换工具、端到端推理引擎与 PyTorch 生态后端，包含以下核心组件与生态入口：

| 组件 / 入口 | 定位 | 目标硬件 / 运行时 | 产物形态 | 入口文档 |
|---|---|---|---|---|
| **[cann_local_lm/](docs/zh/QUICKSTART.md)** | 端侧大模型转换工具链（含 W4A8 GPTQ 量化）与端到端推理引擎 | Kirin / HarmonyOS | `.epair` → `.omc` + 外置权重 | [快速入门](docs/zh/QUICKSTART.md) |
| **[executorch_npu/](executorch_npu/README.md)** | **昇腾 ExecuTorch 生态入口**（ExecuTorch Ascend AOT Backend），覆盖通用模型、文本 LLM、DFlash 投机推理与多模态（单图/音频/多图/视频） | Ascend NPU（910 / 310 系列）+ ExecuTorch 1.5.0 C++ Runtime | `model.pte` + `*.ptd` | [ExecuTorch-NPU 总览](executorch_npu/README.md) |
| **[torch_delegate/](torch_delegate/README.md)** | 共享委派底座：基于 `torch.export` 的 `.epair` 序列化、FX→GE 构图与 C++ 后端（支持 CPU fallback） | CANN GE / Ascend NPU & Kirin | `.epair` + `libtorch_delegate_backend.so` | [TorchDelegate 总览](torch_delegate/README.md) |

## ⬇️ 源码下载

要使用本分支的 X90 算子和 Qwen3.5-0.8B 适配，请克隆本 GitHub 仓库：

```bash
git clone --branch feat/x90-operators https://github.com/originalx1ng/cann_local_lm.git
cd cann_local_lm
```

已有克隆请在 `feat/x90-operators` 分支使用 `git pull --ff-only` 更新。Git 仓库只包含代码、文档和小体积报告；**CANN / OHOS SDK、原始模型权重、编译后的 OMC / 权重及签名二进制需另行准备**。

## 📦 支持模型与芯片

| 生态路径 / 组件 | 支持模型 | 架构特点 / 核心能力 | 支持芯片 |
|---|---|---|---|
| **cann_local_lm**（端侧引擎） | Gemma4（示例为 Gemma 4 E2B） | KV共享 + sliding window + PLE (Per-Layer Embedding)，W4A8 GPTQ 量化，端到端流式推理 | KirinX90 |
| **cann_local_lm**（本分支适配） | **Qwen3.5-0.8B** | Gated Delta Rule 线性注意力与全注意力混合，recurrent state。文本模型 FP16，batch=1、prefill=64、decode=1、KV=2048。功能验证通过，稳定性问题仍待定位 | KirinX90 |
| **ExecuTorch-NPU**（ExecuTorch 生态） | **Qwen3.5**（0.8B / 4B） | 文本 LLM（融合 GDN + FIA v2 + Stateful KV Cache）、**DFlash 投机推理**、**多模态**（全动态分辨率单图、packed 多图与 16 帧视频） | 已验证：`Ascend910_9362`、`Ascend910B3`、`Ascend910B4`、`Ascend310P3`、`Ascend310B1`（导出期按族受理：`Ascend910_93*` / `Ascend910B*` / `Ascend310P*` / `Ascend310B*`，见[支持版本](executorch_npu/docs/supported_versions.md)） |
| **ExecuTorch-NPU**（ExecuTorch 生态） | **Gemma4**（E2B-it） | 文本 LLM（Sliding/Full Attention + PLE + Stateful KV Cache）、**DFlash 投机推理**、**多模态**（原生动态 K 单图、定长窗多段音频、多图与 8 帧视频） | 同上 |
| **ExecuTorch-NPU**（ExecuTorch 生态） | TinyMLP / MobileNetV2 | 端到端快速验证与通用 PyTorch 模型 AOT 导出 | 同上 |

## ⚡️ 运行 Gemma4 和 Qwen3.5-0.8B

以下以 **KirinX90 鸿蒙 PC + HiShell** 为运行环境。模型导出 / OMC 编译在 Linux 主机进行，设备引擎使用 OHOS Native SDK 交叉编译并签名。设备端使用 C++ 测试程序 `bbit`，无需安装 Python；它会执行同步和异步生成测试，不是交互聊天入口。

### 1. 环境与运行文件

- Linux 构建环境：带 KirinX90 支持的 CANN mobile-station 9.3.0，以及匹配的 converter Python、TorchAir 和仓内 torch_delegate；安装步骤见 [构建指南](docs/zh/build_guide.md) 和 [Qwen3.5 环境准备](examples/x90_models/qwen3_5/QUICKSTART.md#1-准备环境)。
- 原始模型：Gemma 4 E2B 或 `Qwen/Qwen3.5-0.8B` 的本地 HF 目录，包含配置、tokenizer 和模型权重。
- 设备运行文件：同一版本的 prefill / decode OMC、完整的外置权重、host embedding、`model.json`、tokenizer、测试配置，以及已签名的 `bbit`、`libcann_lm_engine.so`、`libc++_shared.so`。引擎与 bbit 的构建和签名命令见 [设备引擎构建](examples/x90_models/qwen3_5/QUICKSTART.md#5-构建设备引擎和-bbit并签名)。

新克隆只有源码时，先按第 4 节构建和部署。已有本次验证的设备运行目录时，可直接执行下面的命令。**运行命令在设备 HiShell 终端执行**；`hdc` 用于连接和传文件，系统 `hdc shell` 与 HiShell 的文件命名空间、ELF 执行环境不同。

### 2. 运行 Gemma4（Gemma 4 E2B）

已有部署目录为 `/storage/Users/currentUser/Documents/Gemma4-CANN-X90`，关键文件如下：

```text
Gemma4-CANN-X90/
├── bbit
├── libcann_lm_engine.so
├── libc++_shared.so
├── testcase.json
└── e2e/
    ├── model.json
    ├── tokenizer.json
    ├── gemma4.fp16.embedding_weights
    ├── prefill/prefill.omc + weight/
    └── decode/decode.omc + weight/
```

在 HiShell 中运行：

```sh
cd /storage/Users/currentUser/Documents/Gemma4-CANN-X90
export LD_LIBRARY_PATH=.:${LD_LIBRARY_PATH}
./bbit --config testcase.json
```

`testcase.json` 的 `tokenizer_type` 使用 `BPE`，模型、权重及 tokenizer 路径指向上面的 `e2e/`。更换问题时，修改 `sentences[0].prompt`，保留 Gemma 的对话模板，例如以下 JSON 字段：

```json
{
  "prompt": "<|turn>user\n2 加 2 等于几？请只回答数字。<turn|>\n<|turn>model\n",
  "seed": 99,
  "topK": 1,
  "topP": 1.0,
  "temperature": 1.0,
  "maxGenTokens": 16,
  "repetitionPenalty": 1.0,
  "stopSeq": ["<turn|>", "<eos>"]
}
```

这是 `sentences` 数组中的一个元素，不是完整配置。完整配置结构见 [通用快速入门](docs/zh/QUICKSTART.md#2-设备上安装-engine--编写配置)，部署路径需改为实际的 HiShell 目录。已有运行包中的 `model.json` 与 embedding 文件应配套保留；重新导出的模型应使用同次导出的 host 权重及其元数据。

### 3. 运行 Qwen3.5-0.8B

本次验证的 `native-v6` 运行包部署目录为 `/storage/Users/currentUser/Documents/Qwen35-CANN-X90-Native-20261130`。在 HiShell 中直接运行中文短输入：

```sh
cd /storage/Users/currentUser/Documents/Qwen35-CANN-X90-Native-20261130
export LD_LIBRARY_PATH=.:${LD_LIBRARY_PATH}
./bbit --config testcase_short.json
```

如需保留日志和精度检查用的 tensor dump，使用包内脚本：

```sh
sh run_short.sh
cat run_short.log
cat run_short.exit
# 另外两个用例：完整 64-token prefill、117-token 跨块输入
sh run_full64.sh
sh run_multi.sh
```

脚本将输出写入相应的 `run_*.log`，运行时不会逐 token 显示。中文用例已验证的 16-token 输出为：

```text
我是一个人工智能助手，由阿里巴巴集团旗下的通义实验室自主研发，旨在通过深度学习
```

该文本因 token 上限截断。更换问题请修改 `testcase_short.json` 中的 `sentences[0].prompt` 并保留 Qwen chat template；`tokenizer_type` 为 `Qwen`，`maxGenTokens` 控制生成长度。当前验证范围为每次生成 16 token，更长生成需另行验证。

至少核对 `Generate` 返回 `status 0`、输出非空、同步 / 异步结果一致，以及 `bbit flow: 22/22 passed`；**只看进程退出码为 0 不足以判断生成正确**。模型或算子修改后，按 [CPU / 真机对比步骤](examples/x90_models/qwen3_5/QUICKSTART.md#7-判断是否跑通) 验证 token 和 logits。

现成包的获取、hdc 传包和解包步骤见 [Quickstart：运行现成模型](examples/x90_models/qwen3_5/QUICKSTART.md#路径-a先运行现成模型)。它是本地构建产物，尚未作为 GitHub Release 附件发布。包内配置使用绝对路径，应保留 `Qwen35-CANN-X90-Native-20261130` 目录名。

### 4. 新克隆后从源码构建

**Gemma4：** 按 [构建指南](docs/zh/build_guide.md) 准备 converter 和生产编译器，在 Linux 仓库根目录导出：

```bash
export CANN=/absolute/path/to/Ascend/cann
export CONVERTER_PYTHON=/absolute/path/to/converter-venv/bin/python
source "$CANN/set_env.sh"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH="$PWD/torch_delegate:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$CONVERTER_PYTHON" -m cann_local_lm.converter.cann_lm_converter \
    --hf-path /absolute/path/to/gemma-4-E2B-it \
    --output-dir "$PWD/output/gemma4/e2e" \
    --mode prefill-decode --target-soc KirinX90
```

OMC 编译前，在同一终端设置 X90 编译环境：

```bash
export SOC_VERSION=KirinX90
export GE_EXTERNAL_WEIGHT=2
source scripts/cann_lm_compile/set_env.sh
```

接着按 [通用快速入门中的 epair → OMC 编译及产物说明](docs/zh/QUICKSTART.md) 生成两个阶段的模型，连同 host 权重、tokenizer 和已签名的引擎部署到设备，编写 `testcase.json`，再执行第 2 节命令。导出文件名与现成包可能不同，路径以这次导出的 `model.json` 为准，不要混用旧包配置。

**Qwen3.5-0.8B：** 使用本分支的完整模型脚本，并在编译时加载 GDN 和四类简单算子两个 vendor 包。完成 [Quickstart 的环境准备](examples/x90_models/qwen3_5/QUICKSTART.md#1-准备环境) 后，在 Linux 仓库根目录执行：

```bash
# CANN、CONVERTER_PYTHON、PROJECT_ROOT、TORCH_DELEGATE_HOME 等按 Quickstart 设置
export HF_MODEL=/absolute/path/to/Qwen3.5-0.8B
export WORK="$PWD/output/qwen35-build-001"
mkdir -p "$WORK"
bash scripts/build.sh third_party
BUILD_DIR="$WORK/compiler" bash scripts/cann_lm_compile/build_cpp.sh
bash operators/x90/test/gated_delta_rule/build_gdn.sh "$CANN" "$WORK/gdn"
bash operators/x90/test/common/build_simple_ops.sh "$CANN" "$WORK/simple"

export COMPILER="$WORK/compiler/cann_lm_compile"
export GDN_OPP="$WORK/gdn/build_out/packages/vendors/cann_local_lm_x90_gdn"
export SIMPLE_OPP="$WORK/simple/opp/build_out/packages/vendors/cann_local_lm_x90_simple"
export MODEL="$WORK/model"
bash examples/x90_models/qwen3_5/export.sh "$CANN" "$HF_MODEL" "$MODEL"
bash examples/x90_models/qwen3_5/compile.sh "$CANN" "$COMPILER" "$MODEL" "$GDN_OPP" "$SIMPLE_OPP"
```

使用新的输出目录；确认 `prefill/om-audit.json` 和 `decode/om-audit.json` 都为 `passed: true`。随后按 [Quickstart 第 4～6 步](examples/x90_models/qwen3_5/QUICKSTART.md#4-组装运行目录) 组装运行目录、签名引擎、打包和传输。源码流程默认生成 `Qwen35-CANN-X90` 目录，设备运行时应进入这个目录；`prepare_runtime.py --device-root` 与 `pack_runtime.py --name` 必须一致。

## 🧩 ExecuTorch 昇腾生态（ExecuTorch-NPU）

[`executorch_npu/`](executorch_npu/README.md) 是昇腾 NPU 接入 PyTorch **[ExecuTorch](https://github.com/pytorch/executorch)** 生态的 Ascend AOT Backend。导出阶段通过 `AscendPartitioner` / `AscendBackend` 将 PyTorch `ExportedProgram` 经 EPAIR/GE 离线编译为标准 `.pte` 与外置权重 `.ptd`；运行阶段由 ExecuTorch 1.5.0 C++ Runtime 通过静态注册的 `AscendBackend` 与 AscendCL 在昇腾 NPU 上执行：

```text
PyTorch ExportedProgram (CPU +cpu wheel, 支持无卡 Lite 导出)
    │  AscendPartitioner + AscendBackend.preprocess (EP → EPAIR → GE → OM)
    ▼
model.pte + ascend.weights.package.ge_aot.ptd  (多 Method 权重复用 / SHA-256 校验)
    │  ExecuTorch 1.5.0 C++ Runtime
    ▼
AscendBackend (静态注册) → AscendCL → Ascend NPU
```

- **解耦的构建 / 导出 / 运行**：导出与离线编译阶段不依赖 NPU 设备在位（Lite 导出），支持 `PyTorch 2.9–2.13 (+cpu)` 与 `ExecuTorch 1.5.0`，产物可跨机器交付到运行设备。
- **文本大模型与状态化推理**：支持多 Method（`prefill` / `decode`）权重复用与显式 Stateful KV Cache 契约；Qwen3.5 与 Gemma4 均已完成英文 MMLU 全量 NPU 验证。
- **DFlash 投机推理**：支持 `--provider dflash` 导出与运行（`prefill` / `draft_block` / `verify` / `verify_single` 归一单 PTE，Artifact ABI 2），详见 [DFlash 投机推理](executorch_npu/docs/dflash.md)。
- **多模态全链能力**：覆盖单图（image→text）、音频（audio→text）、多图与视频（packed 视觉 + scatter 动态 N），采用 manifest 驱动归一单 PTE 编译（内存受限 host 支持 `--split`/`--only`），配套 C++ `mm_session` Runner 与 OCRBench / MMMU / CoVoST / MVBench 评测套件（[多模态设计四册](executorch_npu/docs/design/multimodal/README.md) · [多模态评测支撑](executorch_npu/examples/common/mm_eval/README.md)）。
- **C++ Backend SDK**：源码构建产出 `executorch_npu-*.whl`，同时包含 Python AOT Backend 与 C++ 头文件/静态库/CMake Target（[C++ Backend SDK](executorch_npu/docs/cpp_backend_sdk.md)）。

> 详细架构、版本矩阵与端到端流程请见 **[ExecuTorch-NPU 总览](executorch_npu/README.md)** 与 **[ExecuTorch-NPU 文档索引](executorch_npu/docs/README.md)**。

## 📂 目录结构

```
cann_local_lm/
├── cann_local_lm/                  # 核心源码
│   ├── converter/            # 导出工具链 (HF 模型 → epair → omc 编译)
│   ├── engine/               # 推理引擎 (omc 加载 + 推理执行)
│   ├── models/               # 模型定义 (gemma4 + qwen3_5 + fused_ops 算子)
│   └── quant/                # dopt GPTQ 量化工具链 (auto_quant + dopt_wrapper + dopt_lm + 校准集)
├── torch_delegate/           # torch-delegate: epair 序列化/加载 + C++ backend + .venv 构建
│   ├── csrc/                 # C++ 后端 (epair archive 加载 → GE Graph → OM)
│   ├── torch_delegate/       # Python 包 (api.py + converter/ + epair/ + core/)
│   ├── cmake/                # torch-delegate 专用 CMake 模块
│   ├── docs/                 # torch-delegate 设计文档 + 构建指南
│   ├── tests/                # torch-delegate 单元测试 (C++ GTest + Python pytest)
│   ├── build.sh              # 一站式构建 (deps → cpp → wheel → .run)
│   └── examples/             # 示例 (导出加载/精度对比/异步执行)
├── executorch_npu/           # ExecuTorch-NPU: 昇腾 ExecuTorch AOT Backend (PyTorch → PTE/PTD → NPU 执行)
│   ├── python/executorch_npu/ # Python 包 (AscendPartitioner + compiler + passes + artifacts)
│   ├── runtime/              # C++ Backend (AscendBackend 静态注册 + Manifest/SHA-256 + Stateful API)
│   ├── tools/                # C++ Runner (普通/Stateful/DFlash 投机/多模态 mm_session + GDN 算子注册)
│   ├── examples/             # 模型示例与评测 (TinyMLP / mobilenet_v2 / qwen3_5 / gemma4 文本·投机·多模态 + MMLU/mm_eval)
│   ├── docs/                 # 中英文档 (快速开始/构建/导出/运行/DFlash/多模态设计四册/故障排查/支持版本)
│   ├── tests/                # 单元测试 (C++ GTest + Python pytest)
│   ├── third_party/          # nlohmann/json (vendored, MIT)
│   └── build.sh              # 一站式构建 (C++ Backend → ctest → wheel)
├── docs/                     # 设计文档 (converter + engine + 构建 + 版本演进 + 开发者指南)
├── operators/                # 自定义算子源码与验证
│   └── x90/
│       ├── <op>/             # 算子实现、Host tiling、CPU 参考
│       └── test/             # 单算子编译、部署、精度验证及验收记录
├── examples/                 # 端到端用例 (omc 编译 + NPU 出字验证)
│   └── x90_models/           # 完整模型导出、编译、打包与统一性能采集
├── scripts/                  # 构建脚本 (build.sh + build.conf + set_env*.sh + cann_lm_compile/)
├── tests/                    # 单元测试 (cpp/ + python/)
├── ci/                       # CI/CD
└── cmake/                    # CMake 公共模块 (modules/ + third_party/ + TorchDelegatePackage)
```

### 各目录介绍

| 目录　　　　　　　　　　　　 | 职责　　　　　　　　　　　 | 关键文件　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| ------------------------------| ----------------------------| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **cann_local_lm/converter/**　　　 | HF模型 → epair → omc导出工具链 | `cann_lm_converter.py`(CLI入口) / `loader.py`(加载) / `saver.py`(保存) / `swap.py`(量化swap编排) / `export/`(ge_converter + C++ csrc) |
| **cann_local_lm/quant/**　　　　　 | dopt GPTQ 量化工具链　　　 | `auto_quant.py`(一键量化) / `dopt_wrapper.py`(GPTQ主体) / `dopt_lm/`(vendored GPTQ框架) / `calibrate_sets/`(校准数据) |
| **cann_local_lm/engine/**　　　　　| omc推理引擎　　　　　　　| `api/`(Python接口) / `core/`(核心逻辑) / `backend/`(C++ 后端) / `pipeline/`(推理流水线)　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| **cann_local_lm/models/**　　　　　|模型定义 + 自定义算子　| `gemma4/`(Gemma4ForCausalLM + export_wrapper)  / `fused_ops/`(cann_local_lm:: + npu:: 算子schema+fake-meta)　　　　　　　　　　　　　　　　　　　　　|
| **[torch_delegate/](torch_delegate/README.md)** | epair序列化/加载 + C++ 后端 | `csrc/backend/`(EpairModelLoader → GE Graph → OM) / `torch_delegate/`(api.py + converter + epair + core) / `build.sh`(一键构建) / `examples/`(示例) |
| **[executorch_npu/](executorch_npu/README.md)** | 昇腾 ExecuTorch AOT Backend | `python/executorch_npu/`(AscendPartitioner + AscendBackend.preprocess: EP→EPAIR→GE→OM→PTE/PTD) / `runtime/`(C++ Backend: PTE/PTD加载 + Manifest校验 + Stateful API + ACL执行) / `tools/`(Runner / DFlash / mm_session) / `examples/`(TinyMLP/mobilenet_v2/qwen3_5/gemma4 文本·投机·多模态 + MMLU/mm_eval) / `docs/`(双语文档) / `build.sh`(一键构建) |
| **docs/zh/cann_lm_converter/** | converter设计文档　　　　 | `cli/cli_design.md` / `export/export_design.md` / `quant/quant_design.md` / `README.md`(总览) / `../version_evolution.md`(版本演进)　　　　　　　　　　　　　　　　　　　　　　　　　　　|
| **examples/test_converter/** | 端到端测试用例　　　　　　 | `export_llm_model/`(C++ omc编译 + om_npu_verify出字验证) / `cann_lm_cli_export/run_pd6_cases.sh`(6用例)　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　|
| **scripts/**　　　　　　　　 | 构建脚本　　　　　　　　　 | `build.sh`(根入口: --pkg 全量构建 + -u UT) / `cann_lm_compile/`(C++ 编译 + set_env + 打 .run 包) / `cann_lm_converter/`(wheel 打包 + install.sh P1 venv 一键安装) / `cann_lm_engine/`(engine wheel 打包) / `build_third_party.sh`(自建 json/gtest/makeself) |
| **tests/**　　　　　　　　　 | 单元测试　　　　　　　　　 | `cpp/`(C++ GTest; 跑: `bash build.sh -u` → ASAN+ctest) / `python/`(pytest)　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| **ci/**　　　　　　　　　　　| CI/CD　　　　　　　　　　　| 流水线定义、构建脚本、镜像配置　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |
| **cmake/**　　　　　　　　　 | CMake共享　　　　　　　　 | `modules/`(DelegateCommonFlags + Find*.cmake + TorchDelegateCannCommon) / `third_party/`(ExternalProject下载json/gtest/makeself)　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　　 |

## ⚡️ 快速开始

请按目标场景选择入口：

- **Kirin / HarmonyOS 端侧大模型部署（`cann_local_lm`）**：详见 [快速入门](docs/zh/QUICKSTART.md)，涵盖安装、导出epair、量化导出、omc编译、部署到鸿蒙设备全流程。
- **Ascend NPU ExecuTorch 生态接入（`executorch_npu`）**：详见 [ExecuTorch-NPU 快速开始](executorch_npu/docs/quickstart.md)（源码构建 → 模型导出 PTE/PTD → C++ Runner NPU 验证）；大模型与多模态示例见 [Qwen3.5 示例](executorch_npu/examples/qwen3_5/README.md)、[Gemma4 示例](executorch_npu/examples/gemma4/README.md)。
- **单独使用 `torch_delegate`（`.epair` 导出与 C++ 加载）**：详见 [TorchDelegate 总览](torch_delegate/README.md)。

## 📚 文档

### cann_local_lm 文档（端侧转换与推理引擎）

| 文档 | 内容 |
|------|------|
| [Qwen3.5-0.8B / X90 Quickstart](examples/x90_models/qwen3_5/QUICKSTART.md) | 新仓库环境准备 / 现成包运行 / 源码构建 / HiShell 部署 / 精度对比 |
| [Qwen3.5 真机验收说明](examples/x90_models/qwen3_5/README.md) | 固定形状 / 验证结果 / 已知稳定性问题 / 诊断方法 |
| [快速入门](docs/zh/QUICKSTART.md) | 安装 / 导出epair / 量化导出 / omc编译 / 部署到鸿蒙 |
| [构建指南](docs/zh/build_guide.md) | 构建前置 / 快速构建 / 速查 / FAQ（含环境依赖说明） |
| [版本演进](docs/zh/version_evolution.md) | 发布节奏 / 配套表（HarmonyOS / CANN / 芯片 / PyTorch / TorchNPU） |
| [CLI设计](docs/zh/cann_lm_converter/cli/cli_design.md) | CLI入口 / convert() / 命令行参数 / 调用链 |
| [导出设计](docs/zh/cann_lm_converter/export/export_design.md) | loader / saver / ExportWrapper / C++ 加载 |
| [量化设计](docs/zh/cann_lm_converter/quant/quant_design.md) | W4A8方案 / 轻量化工具GPTQ / swap / 算子规格 |
| [converter总览](docs/zh/cann_lm_converter/README.md) | 跨模块调用链 / 模型差异 / 精度汇总 |

### ExecuTorch-NPU 文档（昇腾 ExecuTorch 生态）

| 文档 | 内容 |
|------|------|
| [ExecuTorch-NPU 总览](executorch_npu/README.md) / [文档索引](executorch_npu/docs/README.md) | 架构工作流、交付物边界与完整文档导航 |
| [快速开始](executorch_npu/docs/quickstart.md) | TinyMLP 导出 PTE/PTD、Runner 编译与 NPU 端到端验证 |
| [源码构建](executorch_npu/docs/build.md) / [模型导出](executorch_npu/docs/export.md) / [C++ 运行](executorch_npu/docs/runtime.md) | 构建/导出/运行三阶段依赖边界、Lite 导出与 AscendBackend 加载 |
| [支持版本](executorch_npu/docs/supported_versions.md) / [C++ Backend SDK](executorch_npu/docs/cpp_backend_sdk.md) | ExecuTorch 1.5.0、CPU Torch、CANN、已验证 SoC 矩阵与 SDK 集成 |
| [DFlash 投机推理](executorch_npu/docs/dflash.md) | Gemma4 / Qwen3.5 DFlash 导出、ABI 2 产物与会话命令 |
| [多模态设计四册](executorch_npu/docs/design/multimodal/README.md) / [多模态评测](executorch_npu/examples/common/mm_eval/README.md) | 单图 / 音频 / 多图与视频方案设计、手术规范与四基准评测套件 |
| [Qwen3.5 示例](executorch_npu/examples/qwen3_5/README.md) / [Gemma4 示例](executorch_npu/examples/gemma4/README.md) | 文本（含 MMLU）、DFlash 投机推理与多模态端到端命令 |

### TorchDelegate 文档

| 文档 | 内容 |
|------|------|
| [TorchDelegate 总览](torch_delegate/README.md) / [文档索引](torch_delegate/docs/README.md) | 编译安装、epair 打包、Fallback Codegen 与 Python/C++ API 参考 |

## 🌐 生态集成

以下项目与cann-local-lm存在上下游依赖或协作关系：

- **[ExecuTorch](https://github.com/pytorch/executorch)**：PyTorch 端侧/轻量化推理框架，本仓 [`executorch_npu/`](executorch_npu/README.md) 提供昇腾 Ascend AOT Backend，将 PyTorch 模型编译为标准 PTE/PTD 并在 Ascend NPU 上执行

- **[GE (Graph Engine)](https://gitcode.com/cann/ge)**：CANN图引擎，cann-local-lm的FX→GE转换和omc编译均基于GE能力
- **[ops-math](https://gitcode.com/cann/ops-math)**：CANN数值计算算子库，为模型导出提供基础数学算子支持
- **[ops-nn](https://gitcode.com/cann/ops-nn)**：CANN神经网络算子库，为模型导出提供NN层算子支持
- **[ops-transformer](https://gitcode.com/cann/ops-transformer)**：CANN大模型算子库，为模型导出提供Transformer结构算子支持
- **[TorchAir](https://gitcode.com/Ascend/torchair)**：将GE接入PyTorch图模式，cann-local-lm converter通过torchair完成FX→GE转换
- **[CANN Toolkit](https://hiascend.com/software/cann)**：CANN软件包（atc / acl），提供omc编译和NPU运行时

## 📝 相关信息

- [贡献指南](CONTRIBUTING.md)
- [安全声明](SECURITY.md)
- [许可证](LICENSE)
- [构建指南](docs/zh/build_guide.md)
- [所属SIG](https://gitcode.com/cann/community/tree/master/CANN/sigs/local-ai)

## 💬 反馈与交流

- **问题反馈**：通过GitCode [Issues](https://gitcode.com/cann/cann-local-lm/issues)提交问题
- **社区互动**：通过GitCode [Discussions](https://gitcode.com/cann/cann-local-lm/discussions)参与交流

---

PS：本项目功能和文档正在持续更新和完善中，欢迎关注最新版本。

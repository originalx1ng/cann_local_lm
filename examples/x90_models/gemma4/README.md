# Gemma4 完整模型

本目录收纳原外层 Gemma 工程的转换、部署、问答和分析脚本。模型实现仍在 `cann_local_lm/models/gemma4/`，引擎仍在 `cann_local_lm/engine/`；这里负责完整模型的构建和使用。

| 文件/目录 | 用途 |
|---|---|
| `compile.sh` | Linux/可选 VM 中准备环境、导出和编译 Gemma 图 |
| `pack_fp16_embeddings.py` | 从 `output/hf/` 的 BF16 checkpoint 打包 FP16 embedding |
| `send_stage.py` | 上传 prefill/decode 图及完整权重，逐文件校验大小与 SHA-256 |
| `ask.cpp`、`ask.sh`、`ask.py`、`ask.cmd` | 历史单问单答程序及辅助脚本 |
| `run_profile.ps1` | 转发到公共性能入口 |
| `analyze_dialogue.py`、`plot_memory_composition.py`、`report.py` | Gemma 的缓存规则校验和专用报告 |
| `output/hf/` | `google/gemma-4-E2B-it` 原始模型与 tokenizer |
| `output/compiled/` | 原 `build-vm/output/e2e` 的导出图、编译图和权重 |
| `output/runtime/` | 原 `device-model` 的 embedding、配置和历史运行程序 |
| `output/trace/` | 每次采集的原始数据、日志和图表 |
| `output/archive/` | 旧构建文件、旧采集器，仅用于追溯 |

## 转换与编译

从发布方准备 `google/gemma-4-E2B-it` checkpoint 放入 `output/hf/`。模型名来自这份 checkpoint 的模型卡；历史版本使用单个 `model.safetensors`，其他版本或分片布局需另行适配。

按 [公共依赖说明](../tools/README.md) 准备 CANN 9.3.0、KirinX90 算子包及依赖。使用 [可选 VM](../vm/README.md) 时，在仓库根目录运行：

```powershell
.\examples\x90_models\vm\connect.ps1 'bash /mnt/hgfs/models/gemma4/compile.sh all'
```

也支持 `source`、`cann`、`tools`、`model` 分阶段执行。源码从共享仓库 **Git HEAD** 创建快照，先提交要编译的修改；快照与 HEAD 不一致时拒绝静默复用，需指定新的 `BUILD_WORK`。默认工作目录 `~/cann-model-build`，结果复制到 `/mnt/hgfs/gemma-output/compiled/`。本次目录迁移没有重编整图。

Windows 侧安装 NumPy 后执行 `python examples/x90_models/gemma4/pack_fp16_embeddings.py`，结果写入 `output/runtime/`。

## 部署与运行

`send_stage.py prefill --target <设备ID>` 和 `send_stage.py decode --target <设备ID>` 上传两阶段图与全部外置权重。还需按 `profiling/models.json` 的设备布局准备 embedding、`model.json`、`tokenizer.json`、配套 `libc++_shared.so`；图和权重不能代替这些文件。换设备部署目录时，需同步调整配置中的绝对路径。

引擎构建与签名参照原仓 [引擎部署脚本](../../../scripts/cann_lm_engine/)。本地历史可执行文件可供对照，但不是 GitHub 发布附件。模型先部署好，再运行公共入口：

```powershell
.\examples\x90_models\run_profile.ps1 -Model gemma -EnableDebug
```

它构建、签名、上传当前引擎与 runner，打印编译时间、TTFT、请求 E2E，结果保存到 `output/trace/<任务>/`。历史单问单答入口另需部署 `ask.sh` 与签名后的 `gemma-ask`，再运行 `python examples/x90_models/gemma4/ask.py --target <设备ID> "问题"`。

历史 trace 使用 [统一分析入口](../profiling/README.md#历史-trace-分析)。Gemma 第二轮检查真实 prefix cache 复用，Qwen 检查保留 Context 但重新 prefill；专用规则分别保留，公共解析和调用方式一致。

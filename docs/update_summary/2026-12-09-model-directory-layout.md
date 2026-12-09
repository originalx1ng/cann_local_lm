# 模型目录整理与可选编译虚拟机

整理日期：2026-12-09。本次归并外层两个模型目录，不改变算子实现或引擎执行逻辑。原目录设计草案由本实际迁移记录取代。完整目录见 [模型示例 README](../../examples/x90_models/README.md)。

## 路径对应

以下新路径均相对 `examples/x90_models/`：

| 原工作区路径 | 新路径 |
|---|---|
| `Gemma4-X90/gemma-4-E2B-it/` | `gemma4/output/hf/` |
| `Gemma4-X90/build-vm/output/e2e/` | `gemma4/output/compiled/` |
| `Gemma4-X90/device-model/` | 产物到 `gemma4/output/runtime/`；`ask.cpp`、`ask.sh` 到 `gemma4/` |
| Gemma 问答、embedding 打包、编译及阶段上传脚本 | `gemma4/` |
| 原 `build-vm/output/qwen35/hf/`、`runtime-native-v6-20261201/`、`exported/` | `qwen3_5/output/` 下的同名目录 |
| 同上其他旧构建与诊断文件 | `qwen3_5/output/archive/build/` |
| Qwen 下载脚本、来源清单 | `qwen3_5/` |
| Qwen 初始尝试说明、算子审计 | `qwen3_5/reports/initial-bringup.md`、`initial-operator-audit.json` |
| 外层两模型 `perf/results/<任务>/`、原 `profiling/results/<模型>/<任务>/` | 各模型 `output/trace/<任务>/` |
| 旧 `perf/` 剩余文件及 Gemma 旧 `engine-build/` | 各模型 `output/archive/`；有效分析脚本已提取入库 |
| 原签名 JAR、源码副本、`build-assets/` | `tools/local/` |
| 原 VM 创建、连接、下载脚本 | `vm/` |
| VM 磁盘、镜像、密钥、辅助构建输出 | `vm/local/` |

原 `qwen3_5/perf/results` 的 401 个文件（39.16 MiB）已按要求删除，不包含在迁移的 trace 中。Qwen 原 `output/20261130/`、`20261201/` 继续保留。

## 入库与使用

代码、操作说明、依赖清单、小体积验证记录入库。`output/`、`tools/local/`、`vm/local/` 被 Git 忽略：权重、OMC、运行包、原始 trace、虚拟机磁盘、OVA、seed ISO、SSH 密钥、签名 JAR 和 SDK 都不上传。正式报告仍在根目录 `reports/`；已上传的同步真机数据压缩包保持原位。

新结果默认写入各模型 `output/trace/`。显式 `-ResultsRoot` 保留原约定 `<指定根目录>/<模型>/<任务>/`。新增 `-CheckOnly` 只检查依赖路径，不构建、不操作设备、不创建结果。

## 验证范围

迁移前确认 VM 没有编译或测试任务，正常关机后迁移，再更新共享路径并开机。新 `vm/connect.ps1` 已连接成功，当前源码、Gemma HF/编译产物、Qwen HF/运行目录及模型脚本共享路径均可读。

迁移前记录文件清单、大小，对模型及 trace 等计算 SHA-256；同卷移动后复核。密钥目录整体移动，没有读取正文。历史采集元数据、源码快照及原始路径保持原样，现用文档链接更新到新位置。

新 VM 创建脚本只做脚本/配置检查，未重新导入整台 VM；整图重编译、新签名工具构建和模型精度回归也不作为本次完成项。

已完成的检查：

- 对迁移数据复核 17,905 个文件、59,717,321,051 字节，SHA-256 全部一致；包括历史 trace、模型资源和签名 JAR。VM 磁盘采用关机后同卷移动并检查清单/大小，没有声称运行中的磁盘哈希不变。
- Qwen 13 个原始模型文件与保存的 ModelScope 来源清单匹配。
- 在临时副本上完整复跑 Gemma 与 Qwen 两份历史 trace 分析，各 16 个请求的 TTFT、请求时长、prefill/decode、token 计数以及 DMA/PSS/SwapPss 峰值均与原结果一致。Qwen 原数据平均采样 401.788 ms，显式使用 `--allow-slow-sampling` 并保留未达标标记；未覆盖原始结果。
- 20 项已有 profiling 回归通过，覆盖两模型的模板/设备布局、debug 开关、TTFT/E2E 口径和异常清理。
- 两模型默认结果路径、自定义 `-ResultsRoot` 兼容行为及缺失 SDK 提示通过；路径测试使用模拟 SDK 文件，仅验证 `-CheckOnly`，不冒充真实编译。
- Python/PowerShell/Shell 语法与 CLI 帮助检查通过；VM seed/共享目录配置、保留 CID、运行锁拒绝、镜像哈希匹配/不匹配分支通过。

当前未找到 HarmonyOS Native SDK，HDC 也未检测到设备，因此本次没有重编引擎或重跑真机。无需恢复旧 `A:\code\MoE建模\sdk\native` 路径；可准备到 `tools/local/sdk/native/`，或用 `-SdkNative` / `CANN_LM_SDK_NATIVE` 指向任意安装位置。

# X90 模型性能与 trace 采集

Gemma 和 Qwen3.5 共用同一个入口、编译程序、设备 runner、采样器和结果格式。模型差异集中在 [models.json](models.json)：部署目录、模型描述文件、tokenizer、对话模板、停止标记。

## 一键运行

查看帮助无需指定模型，也不检查依赖、不编译或操作设备：

```powershell
.\examples\x90_models\run_profile.ps1 --help
.\examples\x90_models\run_profile.ps1 -h
```

在仓库根目录的 PowerShell 中执行，设备需已连接并解锁、HiShell 可用：

```powershell
# 抓 Gemma trace
.\examples\x90_models\run_profile.ps1 -Model gemma -EnableDebug

# 抓 Qwen3.5 trace
.\examples\x90_models\run_profile.ps1 -Model qwen3.5 -EnableDebug
```

两条命令只改变模型名。默认都跑一个短请求，最多生成 24 token。自动完成引擎构建、签名、部署、HiShell 启动、结果回收，并打印引擎编译耗时、TTFT、输入提交到请求完成的 E2E 时间和输出文本。

每次采集会新开一个 HiShell 窗口。达到窗口数量上限时，先关闭空闲窗口再运行；脚本不会向已有终端盲目输入命令，也不会强制结束整个 HiShell 应用。

| 参数 | 两个模型的共同含义 |
|---|---|
| `--help` / `-h` / `-Help` | 显示全部参数、默认值和常用示例，无需指定模型 |
| `-Model gemma` / `-Model qwen3.5` | 实际运行或依赖检查时必选，明确选择模型 |
| `-EnableDebug` | 编译 `CANN_LM_DEBUG=1`，开启引擎 trace 和 PSS/DMA-BUF 采样；不加则为 0，无新增诊断采集 |
| `-Suite smoke` / `-Suite dialogue` | 1 个短请求 / 历史 16 请求矩阵；默认 `smoke` |
| `-MaxTokens 24` | 每次请求生成上限，默认 24，范围 1–128 |
| `-IntervalMs 250` | debug 内存采样间隔；支持 250、500、1000 ms |
| `-CleanBuild` | 清理构建目标后全量重编；默认增量构建 |
| `-BuildOnly` | 只编译和签名，不操作设备 |
| `-CheckOnly` | 仅检查工具路径并打印当前配置；不编译、不操作设备、不创建结果 |
| `-ResultsRoot <目录>` | 覆盖结果根目录，保留 `<指定目录>/<模型>/<任务>` 约定 |
| `-DeviceModelDir <设备目录>` | 覆盖该模型的部署根目录；仍按模型配置解析其内部布局 |
| `-Target <设备ID>` | 连接多台设备时指定目标 |

还可用 `-WorkspaceRoot`、`-SdkNative`、`-Java`、`-SignerJar`、`-Python`、`-Hdc` 指定工具路径，准备步骤见 [公共依赖](../tools/README.md)。签名 JAR 默认位于 `tools/local/binary-sign-tool.jar`。模型图和权重需要预先部署，不在每次 trace 采集时重新转换。默认设备目录沿用既有部署；HiShell 输入辅助程序要求设备路径不含空格或引号。

本机 SDK / Java 安装在其他位置时，可写入 `tools/local/profile-tools.json`，配置格式和优先级见上述公共依赖说明。入口同时兼容工作区 `build-client/sdk/native`；先用 `-CheckOnly` 验证路径。

构建支持 Windows PowerShell 5.1 和 PowerShell 7。CMake、编译器、签名工具的 stdout / stderr 合并保存为 UTF-8 日志；stderr 中的警告不会单独触发失败，非零退出码仍会终止构建，并提示退出码及对应日志路径。

## 统一结果目录

```text
gemma4/output/trace/<suite>-debug<0或1>-<时间戳>-<任务ID>/
qwen3_5/output/trace/<suite>-debug<0或1>-<时间戳>-<任务ID>/
```

每个任务都有相同的 `build.json`、`capture.json`、`model-profile.json`、`summary.txt`、`summary.json`、`memory-metrics.csv`、`memory-tokens.csv` 及输入/输出文本。开启 debug 时，两者都增加 `memory-events.csv`、`memory-memory.csv`、`driver-samples.raw` 和 `driver-samples/`。

- **Engine compile+link**：主机 `cmake --build` 构建引擎的时间。配置、runner 编译、签名分别计时；不包含模型图编译。增量构建时间不等于全量构建时间。
- **TTFT**：提交输入前到第一个 token 回调，可能包含特殊 token。
- **E2E**：提交输入前到 `RequestWait` 返回；不含模型加载、上下文创建、主机构建和文件传输。请求可能因 token 上限而结束。

两模型使用相同的 8 份原始提示词、请求顺序和指标口径；其聊天模板和 tokenization 按模型分别处理。采集过程会临时延长熄屏时间，并在正常结束或异常退出时恢复。强制结束主机进程后，可用 `hdc shell power-shell timeout -r` 恢复。

## 原有入口

`gemma4/run_profile.ps1`、`qwen3_5/run_profile.ps1` 都仅预选模型并转发同一公共入口。历史结果已迁入各模型的 `output/trace/`。

本工作站根目录 `A:\code\MoE建模\run_profile.ps1` 仍是公共入口快捷方式。原外层两个模型目录已拆分归并，旧采集器保存在各模型 `output/archive/perf/` 供追溯。

分支修改范围、宏实现和验证证据见 [调试宏与统一采集说明](../../../docs/update_summary/2026-12-09-branch-audit-and-debug-switch.md)。

## 历史 trace 分析

公共解析、内存导出和调度由本目录提供；模型专用缓存校验、图表和报告规则由各模型目录提供。以下命令适用于原有完整 16 请求 dialogue 数据，不能把新 smoke 的一个请求当作完整对话实验：

```powershell
python examples/x90_models/profiling/analyze.py examples/x90_models/gemma4/output/trace/dialogue-250ms-20261130-173030 --model gemma --allow-irregular-sampling
python examples/x90_models/profiling/analyze.py examples/x90_models/qwen3_5/output/trace/dialogue-250ms-20261201-115917 --model qwen3.5 --allow-irregular-sampling --allow-slow-sampling
```

分析只读取原始 CSV，但会更新同目录的派生 CSV/JSON、图表及报告；要保持已发布派生结果不变，请先复制该次采集目录后再分析。`--allow-irregular-sampling` 明确保留实际时间空档，绝不插值。Qwen 历史诊断另支持 `--allow-failed-requests`、`--allow-slow-sampling`，使用时保留失败状态和采样未达标标记。

上例 Qwen 历史数据的目标周期是 250 ms，实际平均约 401.788 ms，原摘要已标记 `sampling_rate_within_5_percent=false`，因此必须显式传 `--allow-slow-sampling`；这不会把它改称均匀 250 ms 数据。

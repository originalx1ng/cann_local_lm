# X90 模型性能与 trace 采集

Gemma 和 Qwen3.5 共用同一个入口、编译程序、设备 runner、采样器和结果格式。模型差异集中在 [models.json](models.json)：部署目录、模型描述文件、tokenizer、对话模板、停止标记。

## 一键运行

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
| `-Model gemma` / `-Model qwen3.5` | 必选，明确选择模型 |
| `-EnableDebug` | 编译 `CANN_LM_DEBUG=1`，开启引擎 trace 和 PSS/DMA-BUF 采样；不加则为 0，无新增诊断采集 |
| `-Suite smoke` / `-Suite dialogue` | 1 个短请求 / 历史 16 请求矩阵；默认 `smoke` |
| `-MaxTokens 24` | 每次请求生成上限，默认 24，范围 1–128 |
| `-IntervalMs 250` | debug 内存采样间隔；支持 250、500、1000 ms |
| `-CleanBuild` | 清理构建目标后全量重编；默认增量构建 |
| `-BuildOnly` | 只编译和签名，不操作设备 |
| `-ResultsRoot <目录>` | 覆盖统一结果根目录 |
| `-DeviceModelDir <设备目录>` | 覆盖该模型的部署根目录；仍按模型配置解析其内部布局 |
| `-Target <设备ID>` | 连接多台设备时指定目标 |

还可用 `-WorkspaceRoot`、`-SdkNative`、`-Java`、`-SignerJar`、`-Python`、`-Hdc` 指定构建工具路径。模型图和权重需要预先部署，不在每次 trace 采集时重新转换。默认目录沿用本工作站已有部署；当前 HiShell 输入辅助程序要求设备路径不含空格或引号。

## 统一结果目录

```text
profiling/results/
  gemma/<suite>-debug<0或1>-<时间戳>-<任务ID>/
  qwen3.5/<suite>-debug<0或1>-<时间戳>-<任务ID>/
```

每个任务都有相同的 `build.json`、`capture.json`、`model-profile.json`、`summary.txt`、`summary.json`、`memory-metrics.csv`、`memory-tokens.csv` 及输入/输出文本。开启 debug 时，两者都增加 `memory-events.csv`、`memory-memory.csv`、`driver-samples.raw` 和 `driver-samples/`。

- **Engine compile+link**：主机 `cmake --build` 构建引擎的时间。配置、runner 编译、签名分别计时；不包含模型图编译。增量构建时间不等于全量构建时间。
- **TTFT**：提交输入前到第一个 token 回调，可能包含特殊 token。
- **E2E**：提交输入前到 `RequestWait` 返回；不含模型加载、上下文创建、主机构建和文件传输。请求可能因 token 上限而结束。

两模型使用相同的 8 份原始提示词、请求顺序和指标口径；其聊天模板和 tokenization 按模型分别处理。采集过程会临时延长熄屏时间，并在正常结束或异常退出时恢复。强制结束主机进程后，可用 `hdc shell power-shell timeout -r` 恢复。

## 原有入口

旧 Qwen `qwen3_5/run_profile.ps1` 仅作为转发入口，调用同一公共实现，不再维护独立采集代码。历史结果保留原位置。

本工作站根目录 `A:\code\MoE建模\run_profile.ps1` 是公共入口的快捷方式，也接受相同参数。外层 Gemma/Qwen 的 `perf/run.ps1` 只是预选相应模型的快捷方式。

分支修改范围、宏实现和验证证据见 [调试宏与统一采集说明](../../../docs/update_summary/2026-12-09-branch-audit-and-debug-switch.md)。

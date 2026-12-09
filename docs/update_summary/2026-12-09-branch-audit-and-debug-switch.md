# 分支复核、调试宏和统一模型采集

整理时间：2026-12-09。复核对象为 `feat/x90-operators`，修改前版本 `bb5f547`。以已合入的官方上游 `9061287` 为基线，检查本地新增内容；比较时忽略换行符和纯空白差异，避免把整段上游代码误判为本地新增。上游更新本身见 [官方更新说明](2026-12-08-official-upstream-changes.md)。

## 当前分支包含哪些修改

相对官方上游，本地历史有 11 个提交，包含一次上游合并。按用途检查如下：

| 范围 | 本地改动及用途 | 本次处理 |
|---|---|---|
| `operators/x90/` | Add、Swish、Softplus、L2Normalize、DepthwiseConv1D、GatedDeltaRule 的设备实现、形状和类型检查、打包及 CPU 参考 | 算子计算与限制保持原样；未发现新增设备端打印 |
| `converter/export/ge_converters/` | X90 专用转换，选择自定义算子，处理非对齐 Concat/Slice 等整图问题，隔离其他芯片路径 | 保留功能适配 |
| `converter/export/csrc/` | 自定义算子注册；X90 保持原始精度、禁用可能复用旧算子的编译缓存 | 保留；这里已有的编译日志来自上游，没有作为本地日志关闭 |
| `converter/saver.py`、`models/export_wrapper.py`、`models/qwen3_5/` | 运行时输入使用真实层号；短 prefill 只用真实 token 更新卷积和递归状态；导出有效长度 | 保留功能修正 |
| `models/fused_ops/chunk_gated_delta_rule.py` | X90 GDN 的类型和导出路径适配 | 保留 |
| `engine/` 的 10 个实现文件及 3 个 trace 头文件 | 权重/模型加载、prefill/decode、组装、采样、回调、上下文管理、内存分配释放等诊断记录 | 全部受统一编译宏控制 |
| `operators/x90/test/` | 生成输入、编译、设备运行、精度比较、非法输入验证 | C++ 普通诊断输出与额外计时受宏控制；实际失败原因、参数用法、测试结论继续输出 |
| `examples/x90_models/qwen3_5/` | 整图导出、编译、兼容性审计、CPU/设备比较、运行包准备与打包 | 启动脚本支持 debug 开关；新增一键性能测试 |
| `tests/`、`torch_delegate/tests/CMakeLists.txt` | 算子参考和数据测试、运行输入命名、短 prefill、单 token prefill、trace 完整性检查；上游合并时的主机测试配置修正 | 增加宏关闭无副作用、启动开关、指标口径与超时恢复测试 |
| README、贡献说明、文档及 `reports/` | X90 使用说明、算子验收记录、Gemma/Qwen trace 报告和上游同步结果 | 保留历史结论；新增本说明和最新入口 |

本次没有改变算子数学计算、模型权重、导出图或者调度策略。这里的分支核对并不等于重新完成全部算子精度验收，原有边界和限制仍见 [算子适配说明](2026-12-08-qwen3.5-0.8b-x90-operators.md) 与 [同步测试结果](2026-12-08-x90-merge-and-test-results.md)。

## 调试宏如何工作

使用 `CANN_LM_DEBUG`，默认 **OFF / 0**，与 `Release`、`Debug` 构建类型独立。

```bash
cmake ... -DCANN_LM_DEBUG=OFF
cmake ... -DCANN_LM_DEBUG=ON
```

宏的定义在 `engine/utils/debug_config.h`，CMake 从 `engine/cmake/debug.cmake` 向 backend 和引擎传播同一个值。关闭时，`CANN_LM_DEBUG_ONLY(...)` 中的语句由预处理器移除，参数也不会求值；三个 trace 头文件中的实现同时移除。不是仅仅运行时跳过 CSV 写入。

这会关闭本地添加的：

- `PerfSpan`、`PerfContext`、缓存命中与 backend 返回状态记录。
- 模型、权重、tokenizer、embedding、KV/线性状态、prefill/decode、采样和回调的分段计时。
- `MemoryTrace`、`MemoryScope`、权重清单查询，以及 tensor、映射和 scale buffer 的分配释放记录。
- 独立算子工具中的普通诊断打印、设备名称查询和额外耗时测量。

**上游已有的日志、错误诊断以及用户要求的测试结果继续输出。** 比如运行失败原因、TTFT、端到端耗时、精度测试 PASS/FAIL，都是使用工具所需的结果。Python 离线分析脚本也不会因为引擎宏关闭而停止输出报告。

宏开启只是允许诊断代码编入库，还需要运行时开关选择文件。新生成的 `run_short.sh`、`run_full64.sh`、`run_multi.sh` 默认关闭诊断，加 `--debug` 才开启；如果部署的是 OFF 库，会明确提示重新编译。`--no-debug` 可以关闭 ON 库的 trace，但不能移除已经编入的代码。

新启动器还会清理继承来的 trace/dump 环境变量，避免上次测试遗留设置。张量内容 dump 开销大，需要额外设置 `CANN_LM_DUMP_TENSORS=1`；普通 debug 采集不会自动打开它，也不会默认启用逐权重信息查询。

独立算子工具的 PowerShell 构建入口使用 `-EnableDebug`；Linux 构建入口使用 `CANN_LM_DEBUG=1 bash build_*.sh ...`。旧运行包需要重新生成、打包才能获得新的启动脚本。

## 一键入口

仓库内正式入口：[run_profile.ps1](../../examples/x90_models/run_profile.ps1)。Gemma 和 Qwen3.5 共用构建、采集和计时实现，区别仅在 `profiling/models.json` 中的模型配置。它沿用历史 `capture_memory.py → run_dialogue.sh → profile-dialogue` 的 C API 测试方式，将所需采集程序和提示词收进仓库。

在本工作站 PowerShell 执行：

```powershell
& 'A:\code\MoE建模\cann_local_lm\examples\x90_models\run_profile.ps1' -Model qwen3.5
```

默认跑一个短提示词请求，最多生成 24 个 token，编译 OFF 引擎，不采集内部 trace 和额外的内存采样。它会自动编译、签名、上传、在新 HiShell 中运行、收回结果，并打印生成文本与时间。

```powershell
# 开启内部 trace 和每 250 ms 的外部内存采样。
& 'A:\code\MoE建模\cann_local_lm\examples\x90_models\run_profile.ps1' -Model qwen3.5 -EnableDebug

# 历史完整矩阵：长短输入、单轮/多轮/摘要压缩，共 16 个请求。
& 'A:\code\MoE建模\cann_local_lm\examples\x90_models\run_profile.ps1' -Model qwen3.5 -EnableDebug -Suite dialogue

# 要测全量引擎编译时间，加 -CleanBuild；只编译不连接设备，加 -BuildOnly。
```

将上面的 `-Model qwen3.5` 改为 `-Model gemma` 即可采集 Gemma，其他参数和输出完全相同。完整参数见 [统一入口说明](../../examples/x90_models/profiling/README.md)。工作区根目录 `run_profile.ps1`，以及外层 Gemma/Qwen 的 `perf/run.ps1` 都只是快捷转发。旧的仓库 Qwen 启动入口也转发至公共实现。旧的 `qperf.sh` 指向历史固定任务目录，不作为新任务入口。

前提：设备已解锁、HiShell 可用；已有兼容的 prefill/decode 图、权重和 tokenizer。脚本检查这些文件，不重新转换或覆盖模型。新机器仍需准备 OHOS SDK、Python、Java、签名工具和 HDC，可以用 `-WorkspaceRoot`、`-SdkNative`、`-Java`、`-SignerJar`、`-Python`、`-Hdc` 覆盖路径；多设备时指定 `-Target`，模型路径可用 `-DeviceModelDir` 修改。当前 HiShell 输入辅助程序要求设备目录不含空格或引号。

每次运行使用新的时间戳目录，不覆盖历史结果。采集期间临时延长熄屏时间，正常结束或 Python 异常退出时恢复；强制杀死主机进程可能来不及执行恢复，可执行 `hdc shell power-shell timeout -r`。默认短测试最多等待 5 分钟，完整矩阵最多 30 分钟。失败时保留证据，并返回失败状态。

## 三个时间分别表示什么

| 打印项 | 计时范围 | 不包括 |
|---|---|---|
| `Engine compile+link` | 主机执行 `cmake --build ... --target cann_lm_engine` 的实际墙钟时间 | CMake 配置、测试程序编译、签名、传输、模型图编译 |
| `TTFT` | 调用 `GenerateAsync` 提交输入之前，到第一次 token 回调 | 模型加载、上下文创建、主机构建和传输 |
| `E2E` | 同一次输入提交之前，到 `RequestWait` 返回完整结果 | 模型加载、上下文创建、主机构建和传输 |

默认使用增量构建，所以编译时间不能直接当成全量构建速度。脚本会明确打印构建类型，并单列配置、测试程序、签名及主机构建总时间。`-CleanBuild` 强制清理构建目标后重编。

TTFT 的“首 token”是 C API 首次回调，可能涉及特殊 token，不保证等于用户看到的第一个中文字。E2E 表示请求结束，既可能是自然停止，也可能达到 `-MaxTokens` 上限；不保证每次回答在语义上完整。逐请求 CSV 保存结束原因和 token 数，`summary.json` 另存包含上下文准备的时间。

新结果及历史 trace 现已统一保存在各模型的 `output/trace/<任务目录>/`，详见 [目录迁移记录](2026-12-09-model-directory-layout.md)。以下 JSON 中的路径记录的是采集当时位置：

- `model-profile.json`：本次实际使用的模型路径、tokenizer、对话模板与停止标记配置。
- `build.json`、构建/签名日志：构建耗时、宏状态、二进制 SHA256。
- `summary.txt`、`summary.json`：每个请求的 TTFT、E2E 和中位数。
- `memory-metrics.csv`、`memory-tokens.csv`、提示词和输出文本：原始请求级证据。
- 开启 debug 时，还会有 `memory-events.csv`、`memory-memory.csv`、`driver-samples.raw`、`driver-samples/` 和采样统计。

debug 中的额外内存查询和文件写入会影响性能。内存分配账本也不等于 PSS 或 NPU 实际驻留内存；对比性能时使用相同模式，分析内存时区分这些口径。

## 调试宏首次改动的验证结果（b209067）

- 主机 C++ 引擎 ASAN 回归：OFF 和 ON 各 **547 项通过**，各有 1 项上游已有的禁用测试。此次没有重跑 converter/delegate 全套测试，因为它们的计算代码没有变动。
- Python 启动/打包/指标测试 **15 项通过**，包括从 ELF 字符串识别构建能力、启动参数清理、失败退出码及恢复设备熄屏时间。
- OHOS ARM64 引擎 OFF / ON 均编译通过；关闭版本的二进制不含新增 `PerfTrace`、`MemoryTrace` 和环境变量入口。
- 3 个设备算子 runner、模型加载 probe、3 个 Linux 图编译工具的 OFF / ON 均编译通过。
- trace 检查覆盖计时嵌套、prefill/decode 归属与内存分配释放配对；OFF 环境即使设置 trace 文件路径也不创建文件。
- 主机严格编译中，上游 `test_c_api.cpp` 的旧聚合初始化缺少新增字段，产生 `missing-field-initializers` 警告；仅在验证命令中将这一类降为警告，其他 `-Werror` 保持，未为此修改上游测试源文件。

真机各跑一个相同短请求，最多生成 24 token，实际为 20 次回调、21 个结果 token（包含停止 token）。两个版本的完整 token ID 和输出文本一致：

| 模式 | 引擎编译+链接 | TTFT | 请求 E2E | 新增内部 trace / 外部内存采样 |
|---|---:|---:|---:|---|
| OFF | 11.626 s | 4.069 s | 37.451 s | 无 |
| ON | 14.528 s | 4.065 s | 33.295 s | 有；trace 完整性检查通过 |

这里的构建命令采用增量模式。两次推理没有控制热状态、后台负载或运行顺序，不是性能基准，不能因为 ON 的 E2E 较短就断定调试代码提高了性能。本次重点是验证开关、结果一致性、计时输出和 trace 完整性，没有重新跑 16 请求的长时间回归。

实际发现并修复了 OHOS `grep` 在 ELF 内嵌 NUL 字节之后查找字符串可能漏匹配的问题。启动器改用 `strings` 提取字符串后检查，避免把已经开启宏的库误判为普通库。

可追溯数据见 [本次验证记录](assets/2026-12-09-debug-validation.json)。原始二进制、逐 token CSV 和内存采样保留在本地结果目录，不上传大体积构建产物。

## 后续统一 Gemma / Qwen 入口的验证

在 `b209067` 基础上，把原来放在 Qwen 目录下的通用构建、采集、采样和 runner 移到 `examples/x90_models/profiling/`。两模型使用同一个入口和同一个 C++ runner；配置保存于 `models.json`，每次实际使用的配置也保存为 `model-profile.json`。Gemma 的 `e2e/model.json`、BPE、`<|turn>` 模板与 Qwen 的 `runtime_model.json`、Qwen tokenizer、`<|im_start|>` 模板各自保留。

两模型原有的八份输入文本逐文件一致，现在只保留一份。测试验证了 C++ 实际读取配置后的首轮模板、多轮拼接、已有结束标记不重复追加、停止 token 和设备目录解析。连同原有启动、打包、计时和新增窗口归属检查，共 **23 项自动化测试通过**。

真机通过同一入口运行以下四种组合，均退出成功：

| 模型 | Debug | 引擎编译+链接 | TTFT | 请求 E2E |
|---|---|---:|---:|---:|
| Gemma | OFF | 11.773 s | 2.154 s | 65.810 s |
| Gemma | ON | 14.147 s | 2.908 s | 56.747 s |
| Qwen3.5 | OFF | 11.162 s | 5.447 s | 41.729 s |
| Qwen3.5 | ON | 14.662 s | 5.415 s | 37.527 s |

每个模型 OFF/ON 的提示词、输出文本和完整 token ID 均一致；OFF 没有新增 trace 或外部内存采样文件，ON 的性能事件归属与分配释放配对均通过检查。两模型 `summary.json` 的字段和计时口径完全相同。仍然是每种组合一个短请求，未重跑完整 16 请求矩阵，也不能用这四个单次结果判断 debug 的性能影响。

测试时遇到过 HiShell 窗口达到上限，脚本没有向旧窗口输入命令；关闭空闲窗口后重试成功。当前入口保留对新窗口和焦点的检查，达到窗口上限时会提示关闭空闲窗口，不强制结束用户正在使用的 HiShell。

完整记录和原始文件校验值见 [统一入口验证记录](assets/2026-12-09-unified-profile-validation.json)。本轮没有修改引擎和算子的计算代码，因此未重复运行此前的全部引擎、converter 和 delegate 测试。

# NNRuntime 失败诊断

本目录用于定位 `backend Run failed` 的底层来源。诊断运行使用独立输出目录，标记 `scope=diagnostic`，不合入正式性能对比。

`prepare_ndk_probe.py` 复用已有运行的签名 engine 和 libc++，核验其哈希，重新编译并签名带探针的 benchmark 可执行文件。探针在可执行文件中导出 `HIAI_NDK_NNExecutor_RunSync`，通过原有 NDKProxy 调用实际 `OH_NNExecutor_RunSync`，记录原始返回码后沿用原状态映射。不注入错误，也不修改生产引擎源文件或共享库。

首选统一入口，在仓库根目录执行：

```powershell
.\examples\aipc_benchmark\run.ps1 run --model gemma --diagnostic
.\examples\aipc_benchmark\run.ps1 run --model gemma --diagnostic --case-ids perf-general_agent-1k-000 --reuse-build examples/aipc_benchmark/output/gemma-1k-rerun-02
```

默认选 8 条，可使用与普通模式相同的模型、场景、来源数据集、ID 和采样参数；具体见上级 README。每次使用新输出目录。单条用例诊断不保证复现需要连续运行历史才触发的故障。

以下两个底层脚本保留兼容，通常无需直接调用（`python` 应指向已配置的项目 Python）：

```powershell
python examples/aipc_benchmark/diagnostics/prepare_ndk_probe.py examples/aipc_benchmark/output/gemma-1k-rerun-02 examples/aipc_benchmark/output/gemma-ndk-diagnostic-NEW
python examples/aipc_benchmark/diagnostics/run_ndk_probe.py examples/aipc_benchmark/output/gemma-ndk-diagnostic-NEW --hdc A:/tools/hdc/hdc.exe --target '<设备ID>'
```

新输出目录必须不存在；复用原运行的输入、生成参数和模型配置。`run_ndk_probe.py` 使用已有 capture 的设备互斥锁和退出清理，并持续保存 runner / hiaiserver 的 HiLog 与相关内核日志，避免只在退出后取日志而丢失故障现场。模型服务进程不存在时只采 runner 日志。

证据文件：

- `runner.stderr`：`AIPC_NDK_BEGIN/END` 对应每次同步调用，包含单调时钟、耗时、原始 OH_NN 返回码与映射后的 HIAI 状态。必须先确认有这些行，才能认定符号拦截生效。
- `records.jsonl`、`hilog.txt`：对应请求、prefill/decode 阶段、引擎错误及后续 Context 清理失败。
- `system_hilog.txt`、`kernel_npu.txt`：实时去重保存的系统证据。采集开始时可能包含前一次运行的环形缓冲记录，须按 PID 和时间归属，不能把旧异常算在新运行上。
- `collector.log`：日志采集错误；空文件只表示采集命令没有抛出异常，不保证系统开放了所有固件日志。
- `progress.html`、`progress.json`：已结束请求数及当前用例；完成数不是底层 RunSync 次数。

原始返回码 `1` 只能确认 `OH_NN_FAILED`，不能单凭该值断言 OOM、超时、某个算子错误或硬件损坏。NPU 全局异常和恢复上下电需要结合对应进程的内核记录；具体异常位含义及算子定位还需要设备运行时/固件的符号定义或任务转储。内核日志时间与 C++ steady clock 不可直接当作同一时基相减。

如果 HiLog 环形缓冲已滚动，先检查设备 `/data/log/hilog/` 中故障时刻相邻的归档分片。`hilog.*.gz` 可补回 Runtime / NNRuntime 错误，`hilog_kmsg.*.gz` 同时带墙上时间和内核时间，可核对异常先后顺序。文件名时间是分片时间，故障可能位于前一个分片；按目标进程和故障时间窗口筛选并记录来源文件，不必复制整机日志。归档不一定在每台设备开放。

排查时区分首次执行失败和后续连锁失败：先找第一条非成功的 RunSync / backend 日志，再检查 `active_generates_` 清理和 `SetContext` 的忙状态。报告中不得用 `ContextDestroy failed` 覆盖首次错误的归因。

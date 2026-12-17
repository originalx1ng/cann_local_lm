---
name: cann-aipc-benchmark
description: 在 cann_local_lm 工程中执行或汇总 Gemma4、Qwen3.5 的 X90 1K 文本性能基准，核验固定数据与逐请求证据，并生成 HTML、CSV、Markdown 报告。
---

# CANN AIPC 基准

这是仓库内 Skill，入口脚本和资源与本文件同目录。先读 [README.md](README.md) 的测量与验收部分；需要对照交接表的内存/生成指标时读 [原验收口径](references/upstream-acceptance.md)。

- 所有实现保持在 `examples/aipc_benchmark/`，不因跑分顺手修改生产引擎、模型或现有 profiling。
- 原始资产先运行 `run.ps1 verify`。实际支持范围是已有 Gemma4 E2B、Qwen3.5-0.8B 的 1K 文本性能；媒体和长档位仅归档。
- 用户授权执行后，检查 HDC 设备、解锁和模型部署状态。统一入口 `run.ps1 run --model ...` 默认每场景 1 条（共 8 条）；完整轮显式加 `--all-cases`。多模型用 `--model qwen3.5 gemma` 串行执行并自动汇总。沿用本次会话已提供的设备和执行授权，不自动扩大用户选择的范围。
- 用 `list --show-ids` 查询数据、`plan --model ...` 或 `run ... --dry-run` 预览精确清单；这些操作不启动设备。用场景、来源数据集、采样数量或 ID/ID 文件选择数据。精确 ID 不再叠加默认采样，4K/32K 仅可查询。参数语义见 README。
- 需要定位后端异常时在同一入口加 `--diagnostic`，无需手工组合诊断脚本；细节见 [diagnostics/README.md](diagnostics/README.md)。诊断二进制和报告不混入普通成绩。多模型默认失败停止，只有用户希望继续时才用 `--keep-going`；设备仍可能在运行的超时/断连不继续启动下一模型。
- 输出目录是唯一运行标识。已有目录不覆盖；超时、断连或加载失败保留证据，先核实在飞进程和设备锁，不能反复启动新进程。
- 统一入口自动更新 progress.html；交付实际路径和更新时间。多模型报告在各模型子目录，对比在 comparison/。仅完成整条请求后完成数才增加，不将数分钟无新增记录直接判为卡死。旧 suite.py 仅用于已有任务接续。
- 只做结果分析时运行 `run.ps1 summarize <目录>`，不用重新启动设备测试。报告入口是 report.html；将实际路径和 complete/incomplete、样本数、速度有效数一起交付。
- 报告明确 native C API 与原 HTTP 口径的区别。无 EOS 时间戳时保留速度 null；无缓存计数时不能声称服务端报告零命中；没有真机记录时不把构建或合成单测叫作跑通。
- 源文件与运行证据分别保存。模型权重、编译产物和报告默认在被忽略的 output/。如需共享精简结果，可复制 summary/report/CSV，附原运行目录和数据集/构建哈希。

示例：`使用这个 Skill，在已连接 X90 上跑两种模型的完整 1K 基准并给出汇总报告。`

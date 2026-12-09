# Gemma / Qwen3.5 trace 最终分析报告

分析日期：2026-12-01；最终版本整理日期：2026-12-03。GitHub 上可直接阅读 Markdown，下载 HTML 后可离线查看正文及全部图表。

| 报告 | 在线阅读 | 离线 HTML |
|---|---|---|
| Gemma 性能与内存分析 | [查看报告](gemma-report.md) | [下载文件](gemma-report.html) |
| Qwen3.5 性能、内存与算子适配分析 | [查看报告](qwen-report.md) | [下载文件](qwen-report.html) |
| Gemma / Qwen3.5 对比分析 | [查看报告](comparison-report.md) | [下载文件](comparison-report.html) |

报告包含加载子阶段、权重载入、逐请求 prefill / decode / sampling、TTFT、单步分位数、内存峰值及发生时刻、全程内存图、加载与清理窗口放大图、采样质量和解释限制。Qwen3.5 主报告内已包含完整算子适配章节，说明五类自定义算子、GE 转换规则、状态与精度修正、历史验收及潜在问题。

Gemma 使用已确认路径 `A:/code/MoE建模/cann_local_lm/examples/x90_models/gemma4/output/trace/dialogue-250ms-20261130-173030`；Qwen3.5 使用 `A:/code/MoE建模/cann_local_lm/examples/x90_models/qwen3_5/output/trace/dialogue-250ms-20261201-115917`。原始 trace 保持不变，原始文件 SHA256 已附在对应报告末尾。

本目录保留三份报告的 Markdown / HTML、10 张 PNG 图和本阅读索引，共 17 个文件。HTML 图片全部内嵌；Markdown 与 PNG 保持同目录即可显示。HTML 中的实现和验收资料链接指向 GitHub，查看这些外部资料需要联网。

两份 trace 都没有精确的权重卸载开始打点；Qwen 实际平均采样间隔约 402 ms；Gemma 与 Qwen 的前缀缓存策略和输出长度不同。报告已说明这些因素对结果解释和横向比较的限制。

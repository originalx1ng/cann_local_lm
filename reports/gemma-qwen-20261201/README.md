# Gemma / Qwen3.5 trace 分析报告

2026-12-01 生成。HTML 内嵌全部报告图片，可单独复制后离线浏览。

| 报告 | 离线 HTML | Markdown |
|---|---|---|
| Gemma 单独分析 | [打开](gemma-report.html) | [查看](gemma-report.md) |
| Qwen3.5 单独分析 | [打开](qwen-report.html) | [查看](qwen-report.md) |
| 对比报告 | [打开](comparison-report.html) | [查看](comparison-report.md) |

报告包含加载子阶段、权重载入、逐请求 prefill / decode / sampling、TTFT、单步分位数、内存峰值及发生时刻、全程内存图、加载与清理窗口放大图、采样质量和解释限制。

Gemma 使用已确认路径 `A:/code/MoE建模/Gemma4-X90/perf/results/dialogue-250ms-20261130-173030`；Qwen3.5 使用 `A:/code/MoE建模/Qwen3.5-0.8B-X90/perf/results/dialogue-250ms-20261201-115917`。原始 trace 和原始分析文件未修改。

同目录附有 10 组 PNG / SVG 图、逐请求与分阶段内存 CSV、场景对比 CSV、`analysis-summary.json` 数值与来源 SHA256，以及 `build_reports.py`。SVG 可用于无损缩放；Markdown 与图片保持同目录即可显示。单独复制 HTML 后，如需打开 CSV 和其他报告，仍须一并保留对应文件。

复现命令（PowerShell，工作目录为 `A:/code/MoE建模`）：

```powershell
.\.venv\Scripts\python.exe 'reports/gemma-qwen-20261201/build_reports.py'
```

脚本重新核对 32 个请求的原始阶段跨度、内存分项之和、分配释放配对、账本峰值与 trace 时钟原点。它只向本报告目录写入派生结果。

注意：两份都没有精确的权重卸载开始打点；Qwen 实际平均采样间隔约 402 ms；Gemma 与 Qwen 的前缀缓存策略和输出长度不同。因此报告将观测差异与可归因范围分开说明。

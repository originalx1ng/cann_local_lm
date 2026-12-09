# X90 完整模型验证

- [Gemma / Qwen 统一性能与 trace 采集](profiling/README.md)：同一个 `run_profile.ps1`，用 `-Model gemma` 或 `-Model qwen3.5` 选择模型。
- [Qwen3.5-0.8B](qwen3_5/README.md)：整图导出、编译、HiShell 部署和生成对照。
- 独立 kernel 和单算子测试继续放在 [x90_operators](../x90_operators/README.md)。

模型导出和适配放在模型目录；构建、性能测试和 trace 采集共用 `profiling/`。可提交脚本、文档和小体积验收记录，模型/权重放在各自 `output/` 下，性能测试产物统一放在 `profiling/results/<模型>/` 下。

# 验收摘要

- [2026-11-30.json](2026-11-30.json)：Add OMC 构建及 X90 真机精度验收，同时记录最初的 CPU 标杆验证。
- [2026-11-30-gdn.json](2026-11-30-gdn.json)：GDN decode/prefill 的 11 组真机验证、Host 负向检查、13 项 CPU 测试及共享 NNRT 的 Add 真机回归。
- [2026-11-30-simple-ops.json](2026-11-30-simple-ops.json)：Swish、SoftplusV2、L2Normalize、K=4 逐通道 Conv1D 的 19 组真机精度、4 组 EPAIR 生产链路真机验证、5 组 Host 参数拒绝及 15 项 CPU 测试。

此目录仅存放可入库的小型摘要。模型、执行器、输入输出、日志和截图位于 `../artifacts/<op>/`，由 Git 忽略；报告中的 `raw_artifacts_local` 相对于仓库根目录。

新报告按 `<date>[-<op>].json` 命名，记录代码版本、工具链、shape/dtype、输入种子、执行环境、SHA256、数值误差和原始证据路径。已有验收结果保留历史测试口径，重新验收另存报告。

2026-12-09 目录迁移后，历史 JSON 内容保持不变，包括源码哈希对应的原始路径。查找本机证据时，将路径前缀 `examples/x90_operators/` 替换为 `operators/x90/test/`；例如 `examples/x90_operators/artifacts/add/runs/device-20261130/` 的现位置是 `operators/x90/test/artifacts/add/runs/device-20261130/`。本次只迁移目录，没有重新运行历史真机验收，也没有改写原始数据。

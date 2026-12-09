# 单算子构建与验证

[源码、开发顺序及目录约定](../README.md)

| 目录 | 内容 |
| --- | --- |
| [add/](add/README.md) | 已验证的 GE 图编译、OHOS 执行器、输入生成、精度校验及部署步骤 |
| [gated_delta_rule/](gated_delta_rule/README.md) | GDN decode/prefill 编译、状态链和边界验收 |
| [common/](common/README.md) | 共享 NNRT 执行器，以及 Swish、Softplus、L2Normalize、DepthwiseConv1D 的构建、数据生成与验收 |
| [reports/](reports/README.md) | 按日期保存的验收摘要，可纳入版本控制 |
| `artifacts/<op>/` | 编译目录、部署包、原始真机输出及日志，由 Git 忽略 |

算子源码位于上一级的各算子目录。已有单元测试继续位于仓库的 `tests/python/operators/x90/`；本目录集中放需要构建模型、部署设备或读取实际输出的验证流程。

源文件通过所在脚本目录定位仓库。运行文档中的命令时统一从仓库根目录执行，输出显式指定到 `artifacts/<op>/`。不同次真机运行使用独立的 `runs/<run-id>/`，保留可追溯的验收证据。

本目录由原来的 `examples/x90_operators/` 整体迁入，包括本地 `artifacts/`。历史验收 JSON 中的原始路径及源码哈希保持原样，对应当前位置见 [验收记录说明](reports/README.md)。

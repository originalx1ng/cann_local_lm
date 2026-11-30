# X90 算子端到端用例

[源码、开发顺序及目录约定](../../operators/x90/README.md)

| 目录 | 内容 |
| --- | --- |
| [add/](add/README.md) | 已验证的 GE 图编译、OHOS 执行器、输入生成、精度校验及部署步骤 |
| [gated_delta_rule/](gated_delta_rule/README.md) | GDN decode/prefill 编译、状态链和边界验收 |
| `common/` | Add/GDN 共享的 NNRT 加载、张量检查及资源管理 |
| [reports/](reports/README.md) | 按日期保存的验收摘要，可纳入版本控制 |
| `artifacts/<op>/` | 编译目录、部署包、原始真机输出及日志，由 Git 忽略 |

后续四个算子的端到端用例分别加入 `swish/`、`softplus/`、`l2_normalize/`、`depthwise_conv1d/`。当前 CPU 标杆与测试已就位，详见开发入口；尚未创建这些算子的设备执行用例。

源文件通过所在脚本目录定位仓库。运行文档中的命令时统一从仓库根目录执行，输出显式指定到 `artifacts/<op>/`。不同次真机运行使用独立的 `runs/<run-id>/`，保留可追溯的验收证据。

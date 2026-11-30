# X90Add

[X90 开发入口](../README.md) · [端到端构建与运行](../../../examples/x90_operators/add/README.md)

当前已实现 Ascend C kernel、Host tiling、shape/dtype 推导和 `kirinx90` 注册。两输入必须同形状、FP16；元素数为正且是 16 的倍数，最大不超过 uint32。暂不支持广播及非对齐尾部。kernel 使用单核、2048 元素分块及队列同步。

- `op_host/`：注册、推导及 tiling 数据。
- `op_kernel/`：FP16 加法实现。
- `x90_add.json`：算子声明。
- `prepare.py`：从安装的 CANN 模板复制到全新构建目录，vendor 为 `cann_local_lm_x90`。

`[8,2048]`、seed 90 已通过真机精度验收；其他形状和性能未验收。[验收报告](../../../examples/x90_operators/reports/2026-11-30.json) 中保留 OMC、输入和输出 SHA256。

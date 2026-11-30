# Swish

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_swish.py)

语义为 `x * sigmoid(x)`，保持输入形状和 dtype；标杆在 FP32 中计算，再转回输入 dtype。已有 FP16/FP32 极值测试，与 PyTorch SiLU 对比。

Ascend C 节点 `X90Swish` 支持静态正维度的 FP16/FP32 输入，内部使用 FP32 Exp、加法和除法，最后恢复输入 dtype。每块处理 256 个元素，尾部通过 DataCopyPad 精确读写。注册与入口分别在 `op_host/`、`op_kernel/`；共享计算代码在 `../common/simple_kernel.h`。

生产 converter 仅对 KirinX90 启用。统一构建与验收入口见 [四算子说明](../../../examples/x90_operators/common/README.md)，生成物放 `examples/x90_operators/artifacts/simple_ops/`。验收覆盖 FP16/FP32、T=1/64、257 元素尾部和大幅正负输入；当前是功能基线，未作性能调优。

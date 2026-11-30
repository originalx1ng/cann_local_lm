# 逐通道 Conv1D（K=4）

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_depthwise_conv1d.py)

针对 Qwen3.5 中导出为 Conv2DV2 的逐通道 Conv1D 场景：输入 `[B,C,L]`，权重 `[C,1,4]`，可选 bias `[C]`，stride=dilation=1、groups=C。标杆支持对称 padding=0 或 3，以四路切片乘加实现，FP32 累加后回写输入 dtype。

prefill 的 padding=3 产生长度 L+3，因果截断由调用方处理；decode 使用历史状态拼接后 padding=0。生产接入必须同时核对状态缓存与输出截断，不能只比较卷积输出 shape。

Ascend C 节点 `X90DepthwiseConv1D` 直接实现四路 FP32 乘加及可选 bias，支持 FP16/FP32、静态正维度和上述 padding 契约。越界位置直接贡献零；输出使用 DataCopyPad，支持非对齐长度和通道数。注册与入口在 `op_host/`、`op_kernel/`。

生产 converter 在 KirinX90 下识别 `[C,1,4]`、groups=C 的 conv1d，校验 stride、dilation、padding 和 bias 后发出新节点，因此不会遗漏 bias。其它卷积仍走原路径。统一构建及比较命令见 [四算子说明](../../../examples/x90_operators/common/README.md)，产物在 `examples/x90_operators/artifacts/simple_ops/`。这不是通用 Conv2D 实现，完整模型的状态缓存与生成流程仍需另行验收。

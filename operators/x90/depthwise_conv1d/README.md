# 逐通道 Conv1D（K=4）

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_depthwise_conv1d.py)

针对 Qwen3.5 中导出为 Conv2DV2 的逐通道 Conv1D 场景：输入 `[B,C,L]`，权重 `[C,1,4]`，可选 bias `[C]`，stride=dilation=1、groups=C。标杆支持对称 padding=0 或 3，以四路切片乘加实现，FP32 累加后回写输入 dtype。

prefill 的 padding=3 产生长度 L+3，因果截断由调用方处理；decode 使用历史状态拼接后 padding=0。生产接入必须同时核对状态缓存与输出截断，不能只比较卷积输出 shape。

现有测试覆盖不同长度、padding、有无 bias，以及非 K=4 权重拒绝。下一步先验证切片乘加分解，需要时增加专用 kernel。端到端用例放 `examples/x90_operators/depthwise_conv1d/`，生成物放 `examples/x90_operators/artifacts/depthwise_conv1d/`。目前仅有 CPU 标杆，未实现通用 Conv2D。

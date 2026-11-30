# SoftplusV2

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_softplus.py)

`beta` 必须有限且大于 0，`threshold` 必须有限；使用严格的 `beta*x > threshold` 条件直接返回输入。其余位置使用 `(max(z,0) + log1p(exp(-abs(z)))) / beta`，其中 `z=beta*x`。标杆以 FP32 计算并回写输入 dtype。

现有测试覆盖 FP16/FP32、多个 beta/threshold、阈值附近和极值，并拒绝 beta=0。下一步验证 X90 的 GE 基元及属性传递，不能用不稳定的 `log(1+exp(z))` 替代。端到端用例放 `examples/x90_operators/softplus/`，生成物放 `examples/x90_operators/artifacts/softplus/`。目前仅有 CPU 标杆。

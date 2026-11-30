# SoftplusV2

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_softplus.py)

`beta` 必须有限且大于 0，`threshold` 必须有限；使用严格的 `beta*x > threshold` 条件直接返回输入。其余位置使用 `(max(z,0) + log1p(exp(-abs(z)))) / beta`，其中 `z=beta*x`。标杆以 FP32 计算并回写输入 dtype。

Ascend C 节点 `X90Softplus` 支持静态正维度的 FP16/FP32 输入。Host 校验 beta/threshold；kernel 在 FP32 中计算稳定公式。当 `e=exp(-abs(z)) < 0.01` 时使用三项 Taylor 展开 `e-e²/2+e³/3`，避免 `log(1+e)` 小值消减；该分支相对截断误差不超过约 `2.6e-7`。阈值分支仍使用严格大于。

注册与入口在 `op_host/`、`op_kernel/`，生产 converter 仅对 KirinX90 启用。验收包含 beta=2.5、threshold=3、负 threshold、边界和极值。统一构建及比较命令见 [四算子说明](../../../examples/x90_operators/common/README.md)，产物在 `examples/x90_operators/artifacts/simple_ops/`。

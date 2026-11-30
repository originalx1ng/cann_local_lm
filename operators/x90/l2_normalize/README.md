# L2Normalize

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_l2_normalize.py)

语义为 `x * rsqrt(sum(x*x, dim, keepdim=True) + eps)`；默认 dim=-1、eps=1e-6，eps 必须有限且大于 0。平方、归约与归一化使用 FP32，最后回写输入 dtype。epsilon 是加到平方和上，不能替换成 `max(sum, eps)`。

Ascend C 节点 `X90L2Normalize` 支持静态正维度、FP16/FP32，归约轴宽度不超过 256，可指定正/负轴。每行 FP32 ReduceSum 后加 eps，再用 Rsqrt 和两次牛顿迭代计算倒平方根，最后乘回输入；非末轴使用有序标量读写并在结束时刷新输出缓存。目前使用单个 block，优先保证模型 D=128 的精度；后续可优化并行归约。

注册与入口在 `op_host/`、`op_kernel/`。验收涵盖 T=1/64、零向量、小值、大值及非末轴；统一构建及比较命令见 [四算子说明](../../../examples/x90_operators/common/README.md)，产物在 `examples/x90_operators/artifacts/simple_ops/`。

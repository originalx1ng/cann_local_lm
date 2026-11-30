# L2Normalize

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_l2_normalize.py)

语义为 `x * rsqrt(sum(x*x, dim, keepdim=True) + eps)`；默认 dim=-1、eps=1e-6，eps 必须有限且大于 0。平方、归约与归一化使用 FP32，最后回写输入 dtype。epsilon 是加到平方和上，不能替换成 `max(sum, eps)`。

现有测试覆盖零输入、小值、常规值、大值，与模型的 `l2norm` 对比。下一步验证 X90 的 Cast、归约和 Rsqrt 等 GE 基元，优先覆盖 `[64,16,128]` 及 decode 形状。端到端用例放 `examples/x90_operators/l2_normalize/`，生成物放 `examples/x90_operators/artifacts/l2_normalize/`。目前仅有 CPU 标杆。

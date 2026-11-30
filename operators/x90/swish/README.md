# Swish

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_swish.py)

语义为 `x * sigmoid(x)`，保持输入形状和 dtype；标杆在 FP32 中计算，再转回输入 dtype。已有 FP16/FP32 极值测试，与 PyTorch SiLU 对比。

下一步在 X90 验证 Sigmoid 与 Mul 的 GE 分解，重点检查大幅负输入、零点和 FP16 精度。端到端用例放 `examples/x90_operators/swish/`，生成物放 `examples/x90_operators/artifacts/swish/`。目前仅有 CPU 标杆，尚未接入生产 converter 或真机验收。

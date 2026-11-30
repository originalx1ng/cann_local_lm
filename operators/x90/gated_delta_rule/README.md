# Gated Delta Rule（KirinX90）

[X90 开发入口](../README.md) · [构建与真机验收](../../../examples/x90_operators/gated_delta_rule/README.md) · [验收报告](../../../examples/x90_operators/reports/2026-11-30-gdn.json) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_gated_delta_rule.py)

已实现 Ascend C kernel、Host tiling、shape/dtype 推导、源码算子包和 GE 图编译，保持生产 converter 的 `ChunkGatedDeltaRule` 名称、输入顺序及 `scale_value` 属性。T=1 decode 和 T=64 prefill 已完成 11 组真机精度验证。prefill 当前使用逐 token 递推，是正确性基线，尚未实现并行分块优化。

## 接口契约

仅支持 B=1、H=16、Dk=Dv=128，T 为 1 或 64，ND 连续布局。

| 名称 | 类型 | 形状/语义 |
| --- | --- | --- |
| query、key、value | FP16 | `[T,16,128]` |
| beta | FP16 | `[T,16]` |
| initial_state | FP16 | `[1,16,128,128]`，最后两维顺序为 **Dv,Dk** |
| actual_seq_lengths | INT32 | `[1]`，有效长度 L 满足 `0 <= L <= T` |
| g（可选） | FP32 | `[T,16]`，省略时等价于 g=0，即不衰减 |
| out | FP16 | `[T,16,128]`，L 之后的位置置零 |
| final_state | FP16 | 与 initial_state 同形状，L=0 时保持初始状态 |
| scale_value | 有限 float 属性 | 默认 1.0；Qwen3.5 使用 `1/sqrt(128)`，允许显式 0 |

Q/K 已在调用前归一化，kernel 不重复归一化。每个有效 token 按以下顺序计算（S 的布局为 Dv×Dk）：

```text
S = exp(g) * S
delta = beta * (v - S @ k)
S = S + delta[:, None] * k[None, :]
out = S @ (scale_value * q)
```

计算、归约和调用内部的状态均使用 FP32；只有输出与最终状态回写 FP16。一次 T=64 调用内部不逐 token 舍入 state，64 次 T=1 调用则每次舍入。因此连续调用必须与同样舍入边界的标杆比较。

Host 拒绝不支持的 shape/dtype 及非有限 scale。序列长度是运行时数据，调用方必须遵守其取值范围；示例 runner 会在发起执行前检查。此包只实现 X90 FP16，仓内注册声明保留的 BF16 不代表本包提供 BF16 kernel。CPU 标杆支持更宽的形状，不能据此推断 kernel 支持范围。

## 实现组织

- `op_host/chunk_gated_delta_rule.cpp`：固定契约验证、输出推导、16 个 block 的 tiling。
- `op_host/gdn_tiling.h`：tokens、has_g、scale 三个 tiling 字段。
- `op_kernel/chunk_gated_delta_rule.cpp`：每个 block 负责一个 head，每次驻留 16 行 FP32 state，按 token 递推；使用显式 DMA/vector/scalar 同步。
- `prepare.py`：从安装的 CANN 模板生成独立工程，vendor 为 `cann_local_lm_x90_gdn`。
- `reference.py`：CPU 数学标杆。端到端测试另用仓内 `torch_recurrent_gated_delta_rule` 作为独立 oracle。

现有融合 CPU fallback 忽略显式 scale，且最终 state dtype 与 fake 声明不同；本次没有改动该 fallback，不能将其直接作为唯一精度标杆。

## 验证范围

已覆盖零/非零初始状态、64 步连续 decode、单块/连续两块 prefill、37 个有效 token、零长度、零 scale、可选 g、gate/beta 边界，以及真机 prefill state 直接传入 decode。输出最大绝对误差 `3.0517578125e-5`，最终状态最大绝对误差 `4.8828125e-4`。

真实 GE 负向测试拒绝了 T=2 和 NaN scale。当前未接回完整 Qwen3.5 模型，四个简单算子的生产替换仍未完成，也未进行完整模型生成结果验证。性能优化优先考虑减少逐行归约/同步开销及 prefill 分块并行。

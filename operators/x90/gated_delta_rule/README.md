# Gated Delta Rule

[X90 开发入口](../README.md) · [CPU 标杆](reference.py) · [测试](../../../tests/python/operators/x90/test_gated_delta_rule.py)

优先实现 decode（B=1、T=1、H=16、Dk=Dv=128），然后实现 prefill（T=64）。目前只有 CPU 标杆，X90 kernel/tiling 未实现。

导出 ABI 为 q/k/v `[T,H,D]`、beta/g `[T,H]`、state `[1,H,Dv,Dk]`；模型参考实现 state 为 `[B,H,Dk,Dv]`。Q/K 在调用前已归一化，kernel 不应重复归一化，显式 scale 只应用一次。

归约和状态计算使用 FP32，按当前 FP16 ABI 在每次调用末尾回写 FP16 state。连续 decode 的比较标杆同样逐次舍入。若改为 FP32 state，须同时修改模型、fake/meta、converter、Host 和端侧缓存。

现有测试覆盖 T=1/64/129、非零初始状态、64 步 FP16 decode、矩形 state 防转置错误和零 scale。与仓内 chunk/recurrent 参考实现比较；现有融合 CPU fallback 忽略显式 scale，且最终 state dtype 与 fake 声明不同，不能直接将其作为唯一标杆。

后续端到端用例放 `examples/x90_operators/gated_delta_rule/`，decode/prefill 在同一算子内分模式维护；生成物放 `examples/x90_operators/artifacts/gated_delta_rule/`。

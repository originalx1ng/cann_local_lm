# X90 GDN 端到端用例

[算子契约与实现](../../../operators/x90/gated_delta_rule/README.md) · [开发入口](../../../operators/x90/README.md) · [真机验收报告](../reports/2026-11-30-gdn.json)

以下命令从仓库根目录运行。依赖 Linux CANN mobile-station 9.3.0、KirinX90 OPP，Windows OHOS Native SDK，以及可执行签名 ELF 的 HiShell 环境。CPU 标杆依赖 PyTorch、NumPy。

## 构建模型和执行器

在 Linux 中使用全新的输出目录：

```bash
export CONVERTER_PYTHON=/path/to/converter-venv/bin/python
bash examples/x90_operators/gated_delta_rule/build_gdn.sh /path/to/Ascend/cann /path/to/new-gdn-build
bash examples/x90_operators/gated_delta_rule/check_contracts.sh /path/to/Ascend/cann /path/to/new-gdn-build
```

`check_contracts.sh` 会实际调用 GE 编译器，检查不支持的 T=2、NaN scale 被拒绝；环境初始化失败不会被误判为契约测试通过。它使用新的 `contract-checks/`，重复检查需换新构建目录或另行归档旧检查结果。

将以下四个模型复制到本地 `examples/x90_operators/artifacts/gated_delta_rule/package/`：

| 构建目录内的模型 | 用途 |
| --- | --- |
| `graph/t1/x90_gdn_t1.omc` | decode、连续 decode |
| `graph/t64/x90_gdn_t64.omc` | prefill、连续两块、短序列 |
| `graph/zero_scale/x90_gdn_zero_scale.omc` | 验证 scale=0 |
| `graph/no_g/x90_gdn_no_g.omc` | 验证省略可选 g 输入 |

在 Windows 编译并签名执行器，随后生成全部测试输入及 CPU 标杆：

```powershell
./examples/x90_operators/gated_delta_rule/build_device.ps1 -SdkNative /path/to/sdk/native -OutputDirectory ./examples/x90_operators/artifacts/gated_delta_rule/package -Java /path/to/java.exe -SignerJar /path/to/binary-sign-tool.jar
python examples/x90_operators/gated_delta_rule/data.py --directory examples/x90_operators/artifacts/gated_delta_rule/package/cases --all
```

执行器静态链接 C++ 运行库，与 Add 共用 `../common/nnrt_runtime.h`；只选择 NNRT 加速器。可选第六个参数让 decode 直接读取真机 prefill 产生的 state：

```text
run_gdn MODEL.omc DATA_DIR OUTPUT_DIR TOKENS STEPS [INITIAL_STATE.bin]
```

每步 `RunSync` 后将实际 final_state 原样复制为下一步的 initial_state；runner 不进行任何 GDN CPU 计算。

## 真机运行和取回

打包 `package/` 中的模型、执行器、脚本与 cases；`expected_*.bin` 仅用于主机比较，可以排除出设备包。使用 `hdc -t <serial>` 指定设备，HiShell PID 用 `hdc -t <serial> shell pidof com.huawei.hmos.hishell` 获取。

Windows HDC 的本地源路径应使用 `Resolve-Path` 得到的原生绝对路径，避免相对路径被复制成整棵目录：

```powershell
tar -cf examples/x90_operators/artifacts/gated_delta_rule/gdn-device.tar -C examples/x90_operators/artifacts/gated_delta_rule/package .
$archive = (Resolve-Path examples/x90_operators/artifacts/gated_delta_rule/gdn-device.tar).Path
hdc -t <serial> file send $archive /proc/<PID>/root/storage/Users/currentUser/Documents/
```

在设备 HiShell 的空闲终端执行：

```sh
mkdir -p "$HOME/Documents/CANN-X90-GDN-20261130"
tar -xf "$HOME/Documents/gdn-device.tar" -C "$HOME/Documents/CANN-X90-GDN-20261130"
cd "$HOME/Documents/CANN-X90-GDN-20261130"
sh ./run_suite.sh results-<new-run-id>
```

结果目录必须是新的，脚本拒绝覆盖已有验收记录。设备 `suite.exit` 和每例 `run.exit` 都为 0 后，通过 HDC 将整个结果目录取回本地 `examples/x90_operators/artifacts/gated_delta_rule/runs/`。再执行：

```bash
python examples/x90_operators/gated_delta_rule/data.py --directory examples/x90_operators/artifacts/gated_delta_rule/package/cases --actual examples/x90_operators/artifacts/gated_delta_rule/runs/results-<new-run-id> --all
```

校验器同时检查输出/state 的字节数、有限性和数值误差；要求输出 `atol=1e-4`、state `atol=1e-3`、二者 `rtol=2e-3` 且相对 L2 误差不超过 `1e-3`。所有期望为零的输出及 inactive token 必须精确为零。标杆使用仓内 recurrent 实现，并在每次调用边界回写 FP16 state。

## 验收用例

| 用例 | 验证点 |
| --- | --- |
| decode_zero_state / decode_nonzero | 零/非零初始状态 |
| decode_chain | 连续 64 次 T=1，实际 state 循环回传 |
| prefill / prefill_chain | T=64，一块及连续两块共 128 tokens |
| prefill_short / empty | L=37 和 L=0，padding 输出及最终状态 |
| zero_scale / no_g / gate_extremes | 显式 scale、可选输入、g=-80/-10/0、beta=0/1 |
| prefill_decode | 将真机 prefill 最终状态直接交给 decode |
| prefill_varying_lengths | 同一执行器依次处理长度 64、17、0、1、53，连续回传 FP16 state |

2026-11-30 的 11 组均通过；当时最高输出误差 `3.05e-5`、最高 state 误差 `4.88e-4`。该次回归记录的 64 次 decode 总 `RunSync` 时间约 187.5 ms（均值 2.93 ms），单个 64-token prefill 约 122.7 ms。这些是带首次执行的验收计时，未做预热或系统性性能基准；当前 prefill 是逐 token 递推版本。共享 NNRT 代码对应的 Add 真机回归也通过，16384 个元素全部一致。

上述单算子验收不代表完整 Qwen3.5 模型及生成结果通过。

2026-12-01 增加变化长度回归，12 组真机输出和状态均通过精度检查。内核在标量读取有效长度前刷新 DCache，避免复用 GM 地址时读到先前调用的长度。整图生成的最新进度见 [Qwen3.5 验证目录](../../x90_models/qwen3_5/README.md)。

## Converter 接入

本包直接注册 `ChunkGatedDeltaRule`，与现有 `ge_converters/_chunk_gated_delta_rule_converter.py` 的七输入、两输出及 `scale_value` 一致，无需改图节点类型。编译 X90 图之前，为该进程设置：

```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/new-gdn-build/build_out/packages/vendors/cann_local_lm_x90_gdn${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}
```

仅在 X90 编译环境加载此 FP16 包。其他芯片或 BF16 路径继续使用对应实现；此处未安装到全局 OPP，也未改变生产 converter 的四个简单算子规则。

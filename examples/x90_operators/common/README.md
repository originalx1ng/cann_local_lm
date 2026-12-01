# X90 四种基础算子验收

本目录维护 Swish、Softplus、L2Normalize 和 K=4 逐通道 Conv1D 共用的构建、数据和 NNRT 执行工具。每个算子的注册和 kernel 入口位于 `operators/x90/<op>/op_host`、`op_kernel`；共享实现位于 `operators/x90/common`。Add/GDN 的独立入口继续保留。

2026-11-30 已完成 19 组单算子及 4 组 EPAIR 生产链路真机精度验证，见 [验收报告](../reports/2026-11-30-simple-ops.json)。

## 编译与导出

Linux 主机需要已配置的 CANN 9.3.0、CPU PyTorch、NumPy、TorchAir 及仓内 `torch_delegate`。输出目录必须不存在：

```bash
CONVERTER_PYTHON=/path/to/venv/bin/python \
  bash examples/x90_operators/common/build_simple_ops.sh /path/to/Ascend/cann /path/to/new-build
```

该命令组装 vendor `cann_local_lm_x90_simple`，构建 Host/tiling 和源算子包，直接调用生产 converter 生成 19 组 GE 图，然后编译 OMC。可设置 `CASE_FILTER='conv_*'` 只编译某组图。所有中间文件都在指定输出目录中。

打包时将共享 `simple_kernel.h` 展开到各个生成的 kernel 入口；维护源码时仍只编辑公共头文件。单算子编译器和生产 `cann_lm_compile` 对 X90 均设置 `must_keep_origin_dtype`，避免 FP32 算子被自动降为 FP16，并设置 `ge.op_compiler_cache_mode=disable`，防止更新源算子包后沿用同签名的旧内核缓存。验收构建另外使用独立缓存目录；仅新建 OPP 输出目录不足以避开全局缓存。更新接入后需要重新编译生产工具及其 `libcustom_pass_plugin.so`。

在完整模型编译进程中保留原有 GDN 包，并追加四算子包：

```bash
export ASCEND_CUSTOM_OPP_PATH=/path/to/new-build/opp/build_out/packages/vendors/cann_local_lm_x90_simple:$ASCEND_CUSTOM_OPP_PATH
```

生产 converter 只在 `LiteConfig(target_soc="KirinX90")` 下发出 `X90Swish`、`X90Softplus`、`X90L2Normalize`、`X90DepthwiseConv1D`。其他 Kirin 型号保持现有转换路径；卷积只匹配 `[C,1,4]`、groups=C 的场景。编译器的自定义注册声明位于 `reg_register.h`。

用真实注册入口和 torch.export 检查接入（两种 target 分别启动新 Python 进程）：

```bash
PYTHONPATH="$PWD/torch_delegate:$PWD" python examples/x90_operators/common/check_converters.py --target KirinX90
PYTHONPATH="$PWD/torch_delegate:$PWD" python examples/x90_operators/common/check_converters.py --target Kirin9000
PYTHONPATH="$PWD/torch_delegate:$PWD" python examples/x90_operators/common/export_simple_epair.py --output /path/to/epair-cases
```

对 EPAIR 使用重新构建的生产编译器（编译目录必须为空，进程能加载同目录注册插件）：

```bash
export LD_LIBRARY_PATH=/path/to/compiler-build:$LD_LIBRARY_PATH
export SOC_VERSION=KirinX90
export GE_FUSION_SWITCH_FILE="$PWD/cann_local_lm/converter/export/csrc/tools/fusion_autoub_off.cfg"
mkdir /path/to/production-swish && cd /path/to/production-swish
/path/to/compiler-build/cann_lm_compile /path/to/epair-cases/swish_fp32/model.json \
  /path/to/epair-cases/swish_fp32/weight_info.json model
```

生成的 `model.omc` 使用相应用例的相同输入、dtype、输入输出字节数运行 `run_graph` 并比较；不能仅以 OMC 编译成功作为验收。

加载 CANN 环境及上述 vendor 后，可对已完成的构建运行真实 GE 负向验证（`contract-checks` 必须尚不存在）：

```bash
python examples/x90_operators/common/check_simple_contracts.py --build /path/to/new-build
```

此检查要求 beta=0、threshold=NaN、越界 axis、eps=0、padding=1 均在 GE/Host 编译阶段被拒绝；初始化失败不会被当作成功拒绝。

## 真机执行和精度比较

Windows 上构建、签名通用执行器：

```powershell
./examples/x90_operators/common/build_runner.ps1 `
  -SdkNative /path/to/sdk/native -OutputDirectory /path/to/package `
  -Java /path/to/java.exe -SignerJar /path/to/binary-sign-tool.jar
```

将 Linux 构建输出的 `package` 内容及已签名 `run_graph` 放到同一目录，通过 hdc 传入设备可访问的 Documents。在已解锁的 HiShell 空闲终端执行 `sh run_suite.sh > runtime.log 2>&1`。执行器只选择 `OH_NN_ACCELERATOR`，检查输入输出数量、dtype 和字节数，拒绝 CPU 回退。

回收 `results` 后在主机运行：

```bash
python examples/x90_operators/common/simple_ops_data.py compare --data /path/to/package --results /path/to/results
python -m unittest discover -s tests/python/operators/x90 -p 'test_*.py' -v
```

数据和独立 PyTorch 标杆由固定种子生成，涵盖 T=1/64、FP16/FP32、非对齐尾部、非默认 beta/threshold、零向量、小幅值、大幅值、非末轴 L2、padding=0/3 和可选 bias。比较器拒绝 NaN、长度错误和超出逐元素容差的结果，写出 `precision.json`。

生成物统一归档到 `examples/x90_operators/artifacts/simple_ops/`；入库摘要位于 `reports/`。只完成单算子验收并不代表完整 Qwen3.5 已经运行，也不代表当前基线 kernel 已完成性能优化。

整图串联还需要检查数据搬运：2026-12-01 的 Qwen3.5 最小复现中，宽度 4/68/71 的内置 `ConcatD`、`StridedSlice` 输出错误，同一输入的自定义卷积逐元素正确。X90 converter 现将非对齐拼接转换为轴 0 连续拼接，并用 `GatherV2` 实现非对齐静态切片；相关回归在 `examples/x90_models/qwen3_5/check_graph_compat.py`。卷积和 L2 kernel 的标量 GM 读取也在入口刷新 DCache；该防护本身不能修复内置搬运算子的误差。

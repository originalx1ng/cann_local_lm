# 从新代码仓运行 Qwen3.5 / X90

## 当前工作站的一键性能测试

设备连接并解锁、HiShell 可用，且已有部署好的 Qwen3.5 模型时，直接在 PowerShell 执行：

```powershell
& 'A:\code\MoE建模\cann_local_lm\examples\x90_models\run_profile.ps1' -Model qwen3.5
```

自动编译、签名、上传和运行，明确输出引擎编译耗时、TTFT、输入提交到请求完成的 E2E 耗时以及生成文本。默认一个短请求、最多 24 token；`-EnableDebug` 打开编译宏与 trace/内存采样，`-Suite dialogue` 跑历史 16 请求矩阵，`-CleanBuild` 测全量引擎构建。Gemma 使用同一入口，只改成 `-Model gemma`。完整参数见 [统一采集说明](../profiling/README.md)，计时定义和验证结果见 [2026-12-09 使用说明](../../../docs/update_summary/2026-12-09-branch-audit-and-debug-switch.md)。

以下运行包和转换步骤保留其历史版本背景；新的源码启动脚本默认关闭 debug，`run_short.sh --debug` 等需要使用 `CANN_LM_DEBUG=ON` 重新构建的引擎库。

适用基线：Qwen3.5-0.8B 文本模型，FP16，batch=1，prefill=64，decode=1，KV=2048。2026-12-01 已验证三类提示词各生成 16 个 token；仍保留一次未定位的 logits 停滞问题，不能视为稳定性验收通过。

## 先确认拿到的是完整版本

```bash
git clone --branch feat/x90-operators https://github.com/originalx1ng/cann_local_lm.git
cd cann_local_lm
git log -1 --oneline
```

本分支包含 2026-12-01 的整图修复：非对齐 Concat/Slice 转换、短 prefill 的状态更新、实际层号的运行时输入命名，以及本目录的 export/compile/prepare/pack 脚本。`93f0e5a` 仅包含此前的算子开发，不能直接复现 native-v6；已有旧克隆请在 `feat/x90-operators` 分支执行 `git pull --ff-only` 更新后再操作。

Git 只保存代码和小体积报告。以下内容需另行准备：CANN SDK、OHOS Native SDK、签名工具、原始 HF 权重、编译后的 OMC/权重及签名 ELF。获取和路径配置见 [公共依赖说明](../tools/README.md)，可选编译虚拟机见 [vm/](../vm/README.md)。新采集结果默认写入本目录的 `output/trace/`。

## 路径 A：先运行现成模型

如果只想先出字，可以直接复用本次构建的运行包，不需要重新编译 CANN 或安装 Python 到设备。

本工作站的包：

```text
A:\code\MoE建模\cann_local_lm\examples\x90_models\qwen3_5\output\20261130\qwen35-native-v6-20261201.tar
```

大小 6,824,437,760 字节，SHA256：

```text
ad187111064265682f14fe217a41f5d2f27c62998871e3cfc07f3a44327ee413
```

它是本地构建产物，不是 GitHub 已发布的下载附件。内含当前设备上验证过的签名二进制；新设备仍需具备兼容的 X90 系统和 HiShell 执行环境。

Windows PowerShell，在设备连接、解锁并打开 HiShell 后执行：

```powershell
hdc list targets
hdc shell pidof com.huawei.hmos.hishell
# 填入刚查到的数字，不要沿用旧会话 PID。
$hiShellPid = '<HiShellPID>'
$archive = (Resolve-Path 'A:/code/MoE建模/cann_local_lm/examples/x90_models/qwen3_5/output/20261130/qwen35-native-v6-20261201.tar').Path
hdc file send $archive "/proc/$hiShellPid/root/storage/Users/currentUser/Documents/qwen35-native-v6-20261201.tar"
```

在设备 **HiShell 终端**中执行：

```sh
cd /storage/Users/currentUser/Documents
tar xf qwen35-native-v6-20261201.tar
cd Qwen35-CANN-X90-Native-20261130
sh run_short.sh
cat run_short.log
cat run_short.exit
```

包内目录名和配置中的绝对路径已经绑定，须保留 `Qwen35-CANN-X90-Native-20261130`。已有同名目录时，先保留旧结果或使用下面的源码打包流程生成另一个部署目录；不要把不同版本的图和权重混在一起。

中文用例的 16-token 输出应为：

```text
我是一个人工智能助手，由阿里巴巴集团旗下的通义实验室自主研发，旨在通过深度学习
```

这是 token 上限截断，不是完整回答。另有 `run_full64.sh` 和 `run_multi.sh`。脚本将输出重定向到对应的 `run_*.log`，运行时终端不会逐 token 显示。

直接运行自定义配置时：

```sh
export LD_LIBRARY_PATH=.:${LD_LIBRARY_PATH}
./bbit --config testcase_short.json
```

修改 `sentences[0].prompt` 可更换问题，但应保留 Qwen chat template；`maxGenTokens` 控制最大生成长度。已验收范围仅为 16 token，更长生成需要另做验证。`bbit` 是测试入口，会同时检查同步和异步请求，并非交互聊天应用。

## 路径 B：修改代码后重新构建模型

以下按本次实际使用的分工组织：Linux 导出/编译模型，Windows 交叉编译设备引擎并传包，HiShell 运行。命令按现有脚本与已用工具链整理，尚未在一台空白机器上重新执行全套安装。

### 1. 准备环境

Linux 需要带 KirinX90 支持的 CANN mobile-station 9.3.0、CMake、C++ 编译器，以及独立的 converter Python 环境。普通服务器 CANN 安装不能仅凭版本号认为具备 X90 OPP。

本次导出环境为 Python 3.10 / PyTorch 2.9.0+cpu / NumPy 2.2.6 / protobuf 3.20.3 / transformers 5.14.1 / safetensors 0.8.0，另有与 PyTorch ABI 匹配的 TorchAir 和仓内 torch_delegate。按 [构建指南的 P1 converter 环境](../../../docs/zh/build_guide.md#p1-converter-venv-安装) 准备；该环境不安装 torch_npu。不要将本机 CPU 精度检查用的其他 PyTorch 版本直接替换导出环境。

准备原始 `Qwen/Qwen3.5-0.8B` HF 模型目录，包含模型配置、tokenizer 和 safetensors 权重。当前工作站可复用 `A:/code/MoE建模/cann_local_lm/examples/x90_models/qwen3_5/output/hf`；新机器需自行准备同一份模型。

从 Linux 仓库根目录设置实际路径：

```bash
export CANN=/absolute/path/to/Ascend/cann
export CONVERTER_PYTHON=/absolute/path/to/converter-venv/bin/python
export HF_MODEL=/absolute/path/to/Qwen3.5-0.8B
export WORK="$PWD/output/qwen35-build-001"
export PROJECT_ROOT="$PWD"
export TORCH_DELEGATE_HOME="$PWD/torch_delegate"
source "$CANN/set_env.sh"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONPATH="$PWD/torch_delegate:$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$CONVERTER_PYTHON" -c 'import torch, torchair, torch_delegate, transformers, numpy, tbe; print(torch.__version__)'
mkdir -p "$WORK"
```

`CONVERTER_PYTHON` 应保留 venv 中的 Python 路径，不要用 `realpath` 将其解析成系统 Python。

### 2. 构建生产编译器及两个算子包

```bash
bash scripts/build.sh third_party
BUILD_DIR="$WORK/compiler" bash scripts/cann_lm_compile/build_cpp.sh

bash operators/x90/test/gated_delta_rule/build_gdn.sh "$CANN" "$WORK/gdn"
bash operators/x90/test/common/build_simple_ops.sh "$CANN" "$WORK/simple"

export COMPILER="$WORK/compiler/cann_lm_compile"
export GDN_OPP="$WORK/gdn/build_out/packages/vendors/cann_local_lm_x90_gdn"
export SIMPLE_OPP="$WORK/simple/opp/build_out/packages/vendors/cann_local_lm_x90_simple"
```

编译器目录中的 `libtorch_delegate_backend.so`、`libcustom_pass_plugin.so` 须保留。两个算子包分别提供 GDN 和 Swish/Softplus/L2Normalize/DepthwiseConv1D；它们在模型编译阶段加载，不需要手动安装到设备全局 OPP。

### 3. 导出并编译完整模型

```bash
export MODEL="$WORK/model"
bash examples/x90_models/qwen3_5/export.sh "$CANN" "$HF_MODEL" "$MODEL"
bash examples/x90_models/qwen3_5/compile.sh "$CANN" "$COMPILER" "$MODEL" "$GDN_OPP" "$SIMPLE_OPP"
```

输出目录必须是新的。确认 `prefill/om-audit.json` 和 `decode/om-audit.json` 均为 `passed: true`，没有 AICPU 回退和缺失输入接口。完整日志在各 phase 的 `build.log`。

### 4. 组装运行目录

```bash
export RUNTIME="$WORK/runtime"
mkdir "$RUNTIME"
cp "$MODEL/model.json" "$MODEL/host_weights_info.json" "$MODEL/host_weights_0.bin" "$RUNTIME/"
cp "$HF_MODEL/tokenizer.json" "$RUNTIME/"
for phase in prefill decode; do
    mkdir "$RUNTIME/$phase"
    cp "$MODEL/$phase/$phase.omc" "$RUNTIME/$phase/"
    cp -a "$MODEL/$phase/weight" "$RUNTIME/$phase/"
done
"$CONVERTER_PYTHON" examples/x90_models/qwen3_5/prepare_runtime.py \
    --hf "$HF_MODEL" --runtime "$RUNTIME" \
    --device-root /storage/Users/currentUser/Documents/Qwen35-CANN-X90
```

必须复制整个 `weight/`，包括 `meta.json`、`delegate_graph_weight_combined`、`weight_0.weight` 和 `SubGraph_*.weight`。

### 5. 构建设备引擎和 bbit，并签名

只改模型或算子时，可以复用同一代码版本、已验证的 `bbit`、`libcann_lm_engine.so`、`libc++_shared.so`。改动引擎 C++ 后需重新构建。以下 PowerShell 命令在 Windows 仓库根目录运行，SDK 必须是 Windows 主机版：

```powershell
$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
$sdk = 'A:/path/to/sdk/native'
$engineBuild = "$repo/output/qwen35-engine"
$runtime = 'A:/path/to/runtime' # 上一步 runtime 的 Windows 可访问路径
$java = 'C:/path/to/java.exe'
$signer = 'A:/path/to/binary-sign-tool.jar'

& "$sdk/build-tools/cmake/bin/cmake.exe" -S "$repo/cann_local_lm/engine/ohos" -B $engineBuild -G Ninja `
    "-DCMAKE_TOOLCHAIN_FILE=$sdk/build/cmake/ohos.toolchain.cmake" `
    "-DCMAKE_MAKE_PROGRAM=$sdk/build-tools/cmake/bin/ninja.exe" `
    "-DOHOS_SDK_NATIVE=$sdk" -DOHOS_ARCH=arm64-v8a -DOHOS_PLATFORM=OHOS -DCMAKE_BUILD_TYPE=Release `
    "-D_NLOHMANN_JSON_INCLUDE_DIR=$repo/executorch_npu/third_party/nlohmann_json/include"
if ($LASTEXITCODE) { throw 'Engine configure failed' }
& "$sdk/build-tools/cmake/bin/cmake.exe" --build $engineBuild --target cann_lm_engine -j 8
if ($LASTEXITCODE) { throw 'Engine build failed' }

& "$sdk/llvm/bin/clang++.exe" --target=aarch64-linux-ohos "--sysroot=$sdk/sysroot" `
    -std=c++17 -O2 -fPIE -pie "-I$repo/cann_local_lm/engine" `
    "-I$repo/executorch_npu/third_party/nlohmann_json/include" `
    "$repo/examples/test_engine/bbit/bbit.cpp" "-L$engineBuild" -lcann_lm_engine `
    '-Wl,-rpath,$ORIGIN' -o "$engineBuild/bbit"
if ($LASTEXITCODE) { throw 'bbit build failed' }

foreach ($name in @('bbit', 'libcann_lm_engine.so', 'libc++_shared.so')) {
    & $java -jar $signer sign -inFile "$engineBuild/$name" -outFile "$runtime/$name" -selfSign 1
    if ($LASTEXITCODE) { throw "Signing failed: $name" }
}
```

此签名方式用于本次 HiShell 开发验证环境，不等同于应用商店发布签名。

### 6. 打包并在 HiShell 运行

回到能访问 runtime 的 Linux 环境，或用 Windows Python 将这些路径换成本地路径：

```bash
"$CONVERTER_PYTHON" examples/x90_models/qwen3_5/pack_runtime.py \
    --runtime "$RUNTIME" --archive "$WORK/qwen35-runtime.tar" --name Qwen35-CANN-X90
```

沿用路径 A 的 hdc 传包方式，将这个包传入 HiShell Documents。设备端执行：

```sh
cd /storage/Users/currentUser/Documents
tar xf qwen35-runtime.tar
cd Qwen35-CANN-X90
sh run_short.sh
cat run_short.log
sh run_full64.sh
sh run_multi.sh
```

新包的目录名是 `Qwen35-CANN-X90`，与路径 A 的现成包不同；它须和 `prepare_runtime.py --device-root` 及 `pack_runtime.py --name` 一致。

### 7. 判断是否跑通

至少检查 `Generate` 的 `status 0`、实际非空文本、同步/异步结果以及 `bbit flow: 22/22 passed`。仅 `run_*.exit=0` 不够，bbit 还包含 ABI 失败路径的检查。

修改模型/算子后应重新对照 CPU：

```bash
PYTHONPATH="$PWD" "$CONVERTER_PYTHON" examples/x90_models/qwen3_5/cpu_reference.py \
    --hf "$HF_MODEL" --cases "$RUNTIME/cases.json" \
    --output "$WORK/cpu-reference.json" --logits-dir "$WORK/cpu-logits"
```

取回各用例的 `run_*.log`、`run_*.exit`、`dumps_*/prefill_tokenizer_ids.bin` 和全部 logits dump，保留同样的目录结构，然后运行：

```bash
"$CONVERTER_PYTHON" examples/x90_models/qwen3_5/compare_device.py \
    --device-results "$WORK/device-results" --reference "$WORK/cpu-reference.json" \
    --cpu-logits "$WORK/cpu-logits" --output "$WORK/comparison.json"
```

日常运行可以直接调用 bbit 且不设置 `CANN_LM_DEBUG_DUMP_TENSORS`；验收脚本默认开启 dump，会占用额外存储。更多故障诊断及已知限制见 [README](README.md) 和 [2026-12-01 报告](reports/2026-12-01.json)。

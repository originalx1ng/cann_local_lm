# X90 Add 端到端示例

[算子源码与约束](../../../operators/x90/add/README.md) · [X90 开发入口](../../../operators/x90/README.md) · [2026-11-30 验收记录](../reports/2026-11-30.json)

以下命令均从仓库根目录执行。

## 构建 Add OMC

需要 Linux CANN mobile-station 9.3.0、KirinX90 OPP、CMake、g++，以及包含 CANN 所需 Python 依赖的 Python 环境。使用全新输出目录；仓内构建输出放在 `examples/x90_operators/artifacts/add/build-<run-id>/`，Linux VM 也可使用独立的外部构建目录。脚本不会清空旧目录或安装到全局 OPP。

```bash
export CONVERTER_PYTHON=/path/to/converter-venv/bin/python
bash examples/x90_operators/add/build_add.sh /path/to/Ascend/cann /path/to/new-build-dir
```

产物：`new-build-dir/graph/x90_add.omc`；算子包在 `build_out/packages/vendors/cann_local_lm_x90`。通过 `ASCEND_CUSTOM_OPP_PATH` 为编译进程加载该包。

注意 `cmake --build build_out --target binary` 在源码发布模式下仍须执行，用来生成 Python 编译入口；仅构建默认目标再 install 会缺少 `dynamic/x90_add.py`。

本次安装包的 `msopgen` 存在两个可复现问题：SoC 名称校验拒绝 `kirinx90`，默认 `new_op_project_template/custom_op` 目录不存在。这里使用同安装包的官方 CMake 模板，Host 配置和 GE 编译目标均为 X90，不修改已安装工具，也不把其他芯片二进制当作 X90 产物。

## 真机验收

在 Windows 构建执行器：

```powershell
./examples/x90_operators/add/build_device.ps1 -SdkNative /path/to/sdk/native -OutputDirectory ./examples/x90_operators/artifacts/add/package
# 如设备应用运行环境要求 ELF 签名，可同时传入 -Java 与 -SignerJar。
python examples/x90_operators/add/add_data.py --data-dir examples/x90_operators/artifacts/add/package
```

执行器静态链接 C++ 运行库，无需部署 `libc++_shared.so`。本次设备通过已签名 ELF 在 HiShell 内执行；`hdc shell` 可用，但直接从该 shell 启动执行器仍返回 `Operation not permitted`。可按以下步骤复现：

1. 将编译出的 `x90_add.omc` 放入 `examples/x90_operators/artifacts/add/package`，与 `run_add`、`run_add.sh`、`x.bin`、`y.bin` 一起打包。运行时需要签名的环境，在前面的构建命令同时传入 `-Java /path/to/java.exe -SignerJar /path/to/binary-sign-tool.jar`。

   ```powershell
   New-Item -ItemType Directory -Force examples/x90_operators/artifacts/add/bundles | Out-Null
   tar -cf examples/x90_operators/artifacts/add/bundles/x90-add-device.tar -C examples/x90_operators/artifacts/add/package run_add run_add.sh x90_add.omc x.bin y.bin
   ```

2. 在设备打开 HiShell，通过 `hdc shell pidof com.huawei.hmos.hishell` 获取当前 PID。将压缩包发送到现有 Documents 目录：`hdc file send examples/x90_operators/artifacts/add/bundles/x90-add-device.tar /proc/<PID>/root/storage/Users/currentUser/Documents/`。这要求当前调试环境能够访问该应用目录；也可以通过设备文件管理器传入同一目录。
3. 在 HiShell 中运行（下列命令不是在 `hdc shell` 中运行）：

   ```sh
   mkdir -p "$HOME/Documents/CANN-X90-Add-20261130"
   tar -xf "$HOME/Documents/x90-add-device.tar" -C "$HOME/Documents/CANN-X90-Add-20261130"
   sh "$HOME/Documents/CANN-X90-Add-20261130/run_add.sh"
   ```

4. 检查 `run.exit=0`，通过 `hdc file recv /proc/<PID>/root/storage/Users/currentUser/Documents/CANN-X90-Add-20261130/output.bin /path/to/device-output.bin` 取回输出，并同样保存 `run.log`、`run.exit`。HiShell 重启后需重新获取 PID。校验输出：

```bash
python examples/x90_operators/add/add_data.py --data-dir examples/x90_operators/artifacts/add/package --actual /path/to/device-output.bin
```

验收要求：16384 个 FP16 元素、没有非有限值、逐元素与 CPU Add 相等。本次真机日志为：

```text
NNRT devices=1
NNRT device id=8987859593747354028 name=HIAI_F type=3
X90Add RunSync succeeded; output bytes=32768
```

`type=3` 对应 `OH_NN_ACCELERATOR`，执行器只选择加速器。本次输出与本地标杆的 SHA256 均为 `7b8419f27fbd8151645830280dcd60263c58c5e6ba5a7134032f0199ea4bd945`；设备端模型及输入 SHA256 也与本地一致。原始输出和日志保存在本地 `examples/x90_operators/artifacts/add/runs/device-20261130/`（忽略生成产物）。本次只验收 `[8,2048]`、seed 90 的 FP16 Add，尚未测试其他形状或性能。

运行库加载需先以 `RTLD_LAZY | RTLD_GLOBAL` 加载 `libhiai_foundation.so`，再加载 `libneural_network_core.so`；该顺序与仓内引擎一致。在本次设备上，先加载 core 的旧实现枚举到 0 个设备；调整后枚举到 `HIAI_F` 并执行通过。

# 公共工具与依赖

这里只保存依赖说明、版本记录和获取/构建脚本。两种模型共用一份工具；SDK、JAR、安装包放在被 Git 忽略的 `local/`。克隆仓库不会自动获得这些本地文件。

| 依赖 | 准备方法 | 默认位置或覆盖方式 |
|---|---|---|
| Python 3.11/3.12 | 安装 Python 并创建虚拟环境；采集仅用标准库 | `-Python <python.exe>`；兼容工作区 `.venv/Scripts/python.exe` |
| HarmonyOS Native SDK | 通过 DevEco Studio/配套 SDK 管理器安装与设备匹配的 Native SDK | `local/sdk/native/`，或 `CANN_LM_SDK_NATIVE`、`-SdkNative` |
| Java 8 以上 | 安装 JDK，设置 `JAVA_HOME` 或加入 PATH | `-Java <java.exe>`；也可放 `local/jdk/` |
| HDC | 使用设备配套调试工具并加入 PATH | `-Hdc <hdc.exe>`；也可放 `local/hdc/hdc.exe` |
| `binary-sign-tool.jar` | 从设备配套 SDK 获取，或按下节构建 | `local/binary-sign-tool.jar` 或 `-SignerJar` |
| 模型图、全部外置权重、配置、tokenizer、`libc++_shared.so` | 按各模型说明构建并先部署 | 本机各模型 `output/`；设备布局见 `profiling/models.json` |

Native SDK 应包含 `llvm/bin/clang++.exe`、`build/cmake/ohos.toolchain.cmake`、`build-tools/cmake/bin/{cmake,ninja}.exe`、`sysroot/`。缺失依赖会在启动前列明路径，不会先创建空结果目录。

在仓库根目录检查环境，不编译、不操作设备、不生成结果：

```powershell
$env:CANN_LM_SDK_NATIVE = 'D:\HarmonyOS-SDK\native' # 换成实际位置
$env:JAVA_HOME = 'D:\Java\jdk'                    # 换成实际位置
.\examples\x90_models\run_profile.ps1 -Model gemma -CheckOnly
.\examples\x90_models\run_profile.ps1 -Model qwen3.5 -CheckOnly
```

生成图表或打包 Gemma embedding 时，给所选 Python 安装 `python -m pip install -r examples/x90_models/tools/requirements.txt`。版本取自现有工作区环境，不上传 `.venv`。

## 签名工具

源码来自 [OpenHarmony developtools_hapsigner](https://gitcode.com/openharmony/developtools_hapsigner)，本工作区保存的源码提交为 `540275bb129b757d20eaccbf66fa52dbb6f4d61a`。Java 二进制签名项目在 `binary_sign_tool/java/`，使用 Maven；它与 HAP 应用包的 `hap-sign-tool.jar` 是不同程序。

准备 Git、JDK、Maven 后，在仓库根目录运行：

```powershell
.\examples\x90_models\tools\prepare_signer.ps1
```

脚本固定源码提交，执行 Maven 构建，把 JAR 和来源记录写进 `tools/local/`，拒绝覆盖已有 JAR。新构建结果仍需在目标设备验证；不能仅凭同名认定与历史文件相同。

本次迁入的既有 JAR 为 12,537,264 字节，SHA-256：`2f0dc54726ce65e89e628a738f1e5c18aa826aef0109768fe6745ef06a247095`。它仅保留本机使用，未上传；尚无证据证明由上述源码提交构建。既有源码副本在 `local/hap-sign-src/`；新脚本默认使用干净的 `local/signer-source/`。

## Linux 模型编译依赖

`local/build-assets/` 保留 CANN 9.3.0 Toolkit、KirinX90 算子包、Torch/torch_npu wheel、离线 apt/pip 包、JSON 和 GoogleTest 源码包，全部不入库。新机器按各模型编译脚本列出的版本准备对应文件，也可直接使用已配置好的 Linux/CANN 环境。可选 VMware 环境见 [vm/README.md](../vm/README.md)。

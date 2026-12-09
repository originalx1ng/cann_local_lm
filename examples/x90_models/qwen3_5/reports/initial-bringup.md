> 这是 2026-11-27 初始失败尝试的历史记录；当前已适配版本与操作步骤见 [Quickstart](../QUICKSTART.md)。文件路径已按 2026-12-09 的目录整理更新，历史结论保留。

# Qwen3.5-0.8B / cann-local-lm / Kirin X90 尝试记录

2026-11-27：未跑通 X90 NPU 推理。已下载并校验官方权重，生成完整模型的 prefill/decode 计算图；X90 编译因多个算子无法分配执行引擎而失败，没有生成 `.omc`，也没有端侧问答结果。

## 本次环境

- 模型：[Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)，从 Qwen 的 ModelScope 官方同名仓库下载，逐文件验证 SHA256；来源版本和摘要见 `../source-manifest.json`。
- 范围：24 层文本模型，18 层线性注意力、6 层全注意力；不包含视觉输入验收。
- 编译：独立 Ubuntu x86_64 虚拟机，既有 CANN 9.3.0 和 KirinX90 算子包，FP16，prefill 长度 64，decode 长度 1，KV 容量 2048。
- 引擎路线：`cann-local-lm` 的 converter / `cann_lm_compile` / `libcann_lm_engine.so`；未改用系统 CANN Kit LLM Engine。
- 源码基线：`02aebbd337c245761e8191f64e84ffaa3eac6502`。核对官方最新提交 `2ddd15b5df32233e55b2abed017a7a5505f7ba95`，相关 Qwen3.5 模型定义、GE converter 和端侧引擎文件没有差异。

## 实际结果

1. 下载完成，全部模型文件 SHA256 校验通过。
2. 原始导出报错：`Qwen3_5ExportWrapper.get_sample_inputs() got an unexpected keyword argument 'prefill_seq'`。
3. 已在 `cann-local-lm/cann_local_lm/models/qwen3_5/export_wrapper.py` 增加可选参数兼容。Qwen 使用固定 KV 缓冲区和显式 delta states，不需要 Gemma 的 prefill 布局参数。此修复已同步到独立虚拟机的源码和 Python 安装目录。
4. 修复后 prefill/decode 图、共享权重、tokenizer 文件均已写出。整体 converter 随后在生成部署 `model.json` 时退出：配置生成器仍要求 Gemma 特有的 `global_head_dim` 和 `bos_token_id`，而 Qwen 原始配置不含这些字段。没有伪造字段绕过。
5. 对已生成的 prefill 图独立执行 X90 编译，CANN `EnginePlacer` 明确报错 `Cannot find engine of op name ... type ...`：

| 算子类型 | 报错节点数 |
| --- | ---: |
| ChunkGatedDeltaRule | 18 |
| Conv2DV2 | 18 |
| L2Normalize | 36 |
| SoftplusV2 | 18 |
| Swish | 60 |

最终 `aclgrphBuildModel failed, status: 4294967295`，进程退出码 255。prefill 失败后没有继续编译 decode；导出图审计显示 decode 也使用这些算子。

这里的结论只针对本次源码、CANN 和 X90 算子包组合：当前标准流程不能直接部署 Qwen3.5。仓库包含模型定义、导出和状态管理代码，不等于每种硬件都已有完整可执行算子链路。

继续跑通需要补充 X90 算子支持或等价分解/转换，并完成 Qwen 部署元数据适配；之后仍需进行真实端侧输出和精度验证。单纯换 API 或更改模型路径不能解决这些编译错误。

## 保留的文件

- 本目录 `../output/archive/initial-compile.log`：完整 X90 编译日志，首批关键错误约第 117 行。
- 本目录 `initial-operator-audit.json`：实际 prefill/decode 图的算子统计，以及与安装的 X90 AiCore 清单对照。清单中缺少某个算子不单独构成失败结论，最终以编译器报错为准。
- `../output/hf/`：已校验的原始模型权重及 tokenizer。
- `../output/exported/`：两套导出图和权重索引。
- `../output/archive/build/compile.log`：接口修复后的导出日志，包含部署元数据错误。
- `../output/archive/build/export-before-fix.log`：原始接口错误日志。
- 虚拟机 `/home/ubuntu/gemma-x90-build/qwen35-e2e/`：完整导出权重与图，保留用于后续适配。

以下命令仅保留历史构建背景：旧 compile.sh 的内部路径也已过时，不能作为当前复现入口。当前编译请按 Quickstart。

```powershell
& 'A:\code\MoE建模\cann_local_lm\examples\x90_models\vm\connect.ps1' 'bash /mnt/hgfs/qwen-output/archive/build/compile.sh graphs'
```

本次构建进程已退出；既有 Gemma 和 Qwen3-8B 端侧部署未被替换。

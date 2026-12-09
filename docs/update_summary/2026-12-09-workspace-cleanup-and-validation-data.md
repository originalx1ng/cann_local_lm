# 工作区清理与 X90 真机验证原始数据归档

执行日期：2026-12-09。代码分支：`feat/x90-operators`。本次只清理已明确指定的中间产物和旧 Qwen 模型版本，没有修改引擎、算子或启动脚本。

## 清理结果

- 已删除 **18 个目录或文件、347 个文件**，累计逻辑大小 **31,126,369,339 字节（28.989 GiB）**。逻辑大小不等同于磁盘实际释放空间。
- 缓存、旧采集器构建目录、一次性迁移脚本、源码传输包：**132.18 MiB**。
- 四个旧 Qwen 运行目录、三个历史安装/更新包：**28.860 GiB**。
- 保留 native-v6 完整运行包及解包目录、原始模型、当前统一采集器构建缓存、SDK、Python 环境、签名工具和历史 trace。
- 保留 `cann_local_lm-sync` worktree 及其原始文件。本次将真机证据复制归档入库，没有删除 worktree 或备份分支。

以下路径均相对于本地工作区 `A:\code\MoE建模`。这些内容原本不在 Git 跟踪范围内，因此不会作为源码删除记录出现在提交中。

| 已删除路径 | 文件数 | 逻辑大小（MiB） |
| --- | ---: | ---: |
| `__pycache__` | 1 | 0.020 |
| `.pytest_cache` | 4 | 0.001 |
| `Gemma4-X90/perf/dialogue/build` | 66 | 6.120 |
| `Qwen3.5-0.8B-X90/perf/build` | 66 | 6.389 |
| `cann_local_lm/examples/x90_models/qwen3_5/perf/build` | 132 | 11.991 |
| `artifacts/debug-gate/edit.py` | 1 | 0.002 |
| `artifacts/debug-gate/prepare_profiler.py` | 1 | 0.002 |
| `Gemma4-X90/build-vm/output/debug-gate-source.tar.gz` | 1 | 26.897 |
| `Gemma4-X90/build-vm/output/debug-gate-update.tar.gz` | 1 | 26.933 |
| `Gemma4-X90/build-vm/output/sync-20261208-source.tar.gz` | 1 | 26.886 |
| `Gemma4-X90/build-vm/output/unified-profile.tar.gz` | 1 | 26.941 |
| `Gemma4-X90/build-vm/output/qwen35/runtime-20261130` | 19 | 3509.093 |
| `Gemma4-X90/build-vm/output/qwen35/runtime-partial-20261130` | 19 | 3509.523 |
| `Gemma4-X90/build-vm/output/qwen35/runtime-final-model-20261130` | 6 | 3009.852 |
| `Gemma4-X90/build-vm/output/qwen35/runtime-native-20261130` | 25 | 6507.966 |
| `cann_local_lm/examples/x90_models/qwen3_5/output/20261130/qwen35-runtime.tar` | 1 | 3509.561 |
| `cann_local_lm/examples/x90_models/qwen3_5/output/20261130/qwen35-native-runtime.tar` | 1 | 6508.008 |
| `cann_local_lm/examples/x90_models/qwen3_5/output/20261130/mobile-weight-update.tar` | 1 | 2998.232 |

## 真机原始数据

[下载完整原始数据包](assets/2026-12-08-x90-sync-raw/device-results.tar.gz) · [逐文件 SHA-256 清单](assets/2026-12-08-x90-sync-raw/manifest.json) · [原同步验证报告](2026-12-08-x90-merge-and-test-results.md)

数据来源是 `cann_local_lm-sync/build_sync_ohos/device-results`，对应同步 worktree 提交 `4131e6f0d21152a76dea5e6663e7a22aecdd3ee9`。包括 baseline / synced 两版的主矩阵，以及确定性选择、输入输出 tensor dump 的补充实验。它们是 12 月 8 日验证的历史原始数据，并不是本次重新运行的结果。

- 原始数据完整收录 **452 个文件、87,798,988 字节（83.73 MiB）**。
- 文件内容包括 CSV、生成文本、stdout/stderr、执行状态与 PID，以及 314 个 tensor 二进制 dump。没有裁剪、重新采样或改写内容。
- 额外收录 8 个补充文件：`greedy-dialogue.cpp`、`run-greedy.sh`、`package_recipe.py`、`summarize_validation.py`、`device-manifest.json`、`greedy-baseline-check.json`、`greedy-synced-check.json`、`validation-summary.json`。
- 压缩包包含 **460 个文件**，大小 **60,628,903 字节（57.82 MiB）**。包内 `device-results/` 保留原目录结构；`supplementary/` 存放补充文件。
- 原目录和压缩包内全部文件的大小及 SHA-256 已逐一核对一致，清单还包含整个压缩包的 SHA-256。
- 本包不包含模型权重、引擎部署二进制或虚拟机；相关运行包仍在本地保留。主机回归原始日志仍在 `examples/x90_models/vm/local/output/sync-20261208-host-results`，本次上传范围是上述真机数据及补充文件。

压缩包 SHA-256：

```text
8faadd3270fba99e93f19f0dbc1f7b00b698d30d6dae48307018dad95b109528
```

## 下载、解压与核验

Git clone 后，在仓库根目录的 PowerShell 执行：

```powershell
$rawDir = 'docs/update_summary/assets/2026-12-08-x90-sync-raw'
$rawManifest = Get-Content -LiteralPath (Join-Path $rawDir 'manifest.json') -Raw | ConvertFrom-Json
$rawArchive = Join-Path $rawDir 'device-results.tar.gz'
if ((Get-FileHash -LiteralPath $rawArchive -Algorithm SHA256).Hash -ne $rawManifest.archive.sha256) {
    throw 'Archive SHA-256 mismatch'
}
$extractDir = Join-Path $env:TEMP ('x90-sync-raw-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $extractDir | Out-Null
tar -xzf $rawArchive -C $extractDir
if ($LASTEXITCODE -ne 0) { throw 'Extraction failed' }
foreach ($entry in $rawManifest.files) {
    $file = Join-Path $extractDir $entry.path
    if ((Get-Item -LiteralPath $file).Length -ne $entry.bytes -or
        (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $entry.sha256) {
        throw "File verification failed: $($entry.path)"
    }
}
Write-Output "Verified $($rawManifest.file_count) files: $extractDir"
```

原报告中关于顺序运行、设备锁屏、输出差异、内存统计范围及尚未完成数值 oracle 验收的限制继续有效；公开原始数据不改变这些结论。

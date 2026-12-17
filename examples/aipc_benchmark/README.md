# CANN AIPC 文本性能基准

本例复用 AIPC 交接包的固定文本测试集，在当前已支持的 Gemma4 E2B、Qwen3.5-0.8B 上测量原生 C API 性能。统一入口为 `run.ps1`（内部调用 `cli.py`），实现全部位于本目录。默认执行 **1K × 8 场景 × 1 条 = 8 条/模型**；完整 80 条需要显式选择 `--all-cases` 或每场景 10 条。4K、32K 和 HiDream/Wan 媒体用例仍为归档，不执行。

## 快速使用

在 PowerShell 中运行；`run.ps1` 自动切换到仓库根目录并在结束后恢复原目录，相对路径参数均以仓库根目录为准。入口优先使用工作区 `.venv/Scripts/python.exe`，也可设置 `AIPC_PYTHON`。主机使用 Python 3.11+ 和 Jinja2；运行设备程序不需要 Python。

```powershell
Set-Location -LiteralPath 'A:\code\MoE建模\cann_local_lm'

# 查看可用模型、场景和来源数据集；加 --show-ids 显示具体用例 ID
.\examples\aipc_benchmark\run.ps1 list
.\examples\aipc_benchmark\run.ps1 list --scenarios coding --show-ids

# 只预览选择结果，不构建、不写结果目录、不连接设备
.\examples\aipc_benchmark\run.ps1 plan --model all --scenarios coding math_logic --samples-per-scenario 2

# Gemma 默认 8 条；模型路径和工具路径沿用现有配置
.\examples\aipc_benchmark\run.ps1 run --model gemma

# 两模型串行，各跑 8 条；自动生成进度页和普通测试对比报告
.\examples\aipc_benchmark\run.ps1 run --model qwen3.5 gemma

# 只跑两个场景，每场景 2 条，共 4 条
.\examples\aipc_benchmark\run.ps1 run --model gemma --scenarios coding math_logic --samples-per-scenario 2

# 精确选择用例（不再隐式限制每场景 1 条）；诊断模式增加原始错误码与系统日志
.\examples\aipc_benchmark\run.ps1 run --model gemma --case-ids perf-general_agent-1k-000 --diagnostic

# 完整 80 条；同样可结合 --scenarios/--datasets 只取相应范围的全部数据
.\examples\aipc_benchmark\run.ps1 run --model gemma --all-cases

# 复用已经构建并签名的程序，仍会核验源码和二进制哈希
.\examples\aipc_benchmark\run.ps1 run --model gemma --reuse-build examples/aipc_benchmark/output/gemma-1k-rerun-02
```

**与旧入口的区别：省略采样参数现在默认 8 条，不再默认 80 条。** 之前显式指定 `--samples-per-scenario 1` 的命令保持原意。新输出目录自动带时间戳和随机后缀；`--out` 指定的目录必须不存在。模型串行执行；默认某模型失败后停止后续模型，已完成和失败数据均保留，不自动拼接不同轮次。

## 参数和数据选择

| 参数 | 含义 |
| --- | --- |
| `--model gemma` / `qwen3.5` / `all` | 单模型、全部模型；也可依次写多个模型，按给定顺序执行 |
| `--length 1k` | 当前可执行长度；`list`/`plan` 可查看 `4k`/`32k`，实际执行明确拒绝 |
| `--scenarios coding math_logic` | 只选这些场景，多个值也可以用逗号分隔 |
| `--datasets humaneval` | 按原始数据集名称筛选，可用名称见 `list` |
| `--samples-per-scenario N` | 筛选后每场景最多 N 条，1–10；未给明确 ID 或 `--all-cases` 时默认 1 |
| `--offset N` | 在每个筛选后的场景中先跳过 N 条，默认 0；例如 offset=3、samples=2 选第 4、5 条 |
| `--all-cases` | 选取筛选范围内全部用例，不隐含扩展场景 |
| `--case-ids ID1 ID2` | 精确选择 ID；保留固定数据集顺序，不按输入顺序重排 |
| `--cases-file 文件路径` | UTF-8 文本，每行一个 ID，支持空行和 `#` 注释 |
| `--max-tokens N` | 生成上限，默认 50；1–512，仍须通过部署模型的 KV 容量检查 |
| `--diagnostic` | 采集原始 NNRuntime 返回码、HiLog 和内核日志；标为诊断，禁止加入普通性能对比 |
| `--isolate-cases` | 每条用例使用独立进程，重新加载模型和预热；确认上一进程退出后再执行下一条 |
| `--memory-components` | 与 `--isolate-cases` 一起使用；启用引擎内存分配台账、host trace、PSS/DMA-BUF 采样，标为诊断 |
| `--dry-run` | `run`/`build`/`prepare` 只输出计划，无构建、文件或设备操作 |
| `--keep-going` | 某模型已经退出但测试失败后继续下一模型；超时、断连和构建异常仍停止 |
| `--out 路径` | 新结果目录；单模型目录名仅用 ASCII 字母、数字、点、下划线和连字符 |
| `--reuse-build 路径` | 复用源码哈希一致的签名程序；源码有修改时去掉参数重新构建 |

`--samples-per-scenario`、`--all-cases`、`--case-ids`、`--cases-file` 四选一。精确 ID 不与 offset 混用；ID 被场景/来源过滤掉时会报错，不会静默忽略。未知名称、空选择、错档位 ID 在启动前拒绝。指定 ID 文件可从 `list --show-ids` 中挑选，每行只保留一个 ID。

八个场景为 `knowledge_qa`（知识问答）、`instruction_following`（指令遵循）、`long_context`（长上下文）、`math_logic`（数学逻辑）、`coding`（代码）、`general_agent`（通用 Agent）、`search_agent`（搜索 Agent）、`multilingual`（多语言）。

入口还支持 `verify`（资产核验）、`prepare`（只准备）、`build`（准备并签名，不启动设备）、`summarize <运行目录>`（重新汇总）、`compare <运行目录...> --out <对比目录>`（相同用例/协议的正常运行对比）。`plan --json`、`list --json` 可供脚本读取；`run --help` 显示完整参数。

`--hf-dir` 覆盖主机 HF 目录（需要真实 `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`）；默认位置见 `configs/models.json`。`--model-dir` 覆盖设备模型根目录；这两个覆盖参数仅适用于单模型。`--target` 指定 HDC 设备，省略时自动选择唯一在线设备；`--timeout` 为每个模型整轮超时秒数，默认 86400。`--sdk`、`--java`、`--signer`、`--hdc` 可覆盖工具位置，也复用 `examples/x90_models/tools/local/profile-tools.json` 的 SDK/Java 路径配置。当前电脑如未找到 HDC，可加 `--hdc A:/tools/hdc/hdc.exe`。

运行前连接并解锁 X90，允许 USB/HDC 调试，并具备可打开新窗口的 HiShell。模型图、外置权重、host embedding 必须已按对应模型文档部署。只构建时不操作设备。构建产物及日志留在 `output/`，源码和签名二进制的 SHA-256 写入 build.json。

## Gemma 逐条复位与内存分项

```powershell
# 重新执行原始 trace 批次中失败的 7 条：每条独立进程，默认仍为 1K、50 token。
.\examples\aipc_benchmark\run.ps1 run --model gemma `
  --scenarios instruction_following long_context math_logic coding general_agent search_agent multilingual `
  --isolate-cases --memory-components --keep-going --timeout 1200 `
  --hdc A:/tools/hdc/hdc.exe
```

也可用 `--case-ids` 精确选择单条。去掉 `--scenarios` 则运行全部 8 场景的首条。`--timeout` 在独立进程模式下按每条计；`--keep-going` 允许请求已失败但进程退出和资源释放已验证后继续下一条。超时、断连、内存数据不完整或资源释放未验证时停止，保留证据。`--diagnostic` 的原始返回码探针与这个模式暂不组合。

每条结束后，`reset.json` 检查进程是否消失、分配台账是否清空、模型命名 DMA-BUF 是否释放；本轮新建但仍存活的 >200 MB 匿名服务缓冲区归属不明时停止。HiAI 同时服务其他客户端，其他全局缓冲区单独保留，`full_service_baseline_restored` 明确记录是否恢复到原基线，不把每块服务缓冲区都归因于 Gemma。只关闭本次创建、已结束且仍在前台的 HiShell 窗口，不关闭用户其他窗口。下一条重新创建进程、执行器和 Context，并重新预热。这个流程重置应用状态，**不宣称复位了 NPU 驱动**，也不清空系统文件缓存。

若进程已退出但设备仍报 NPU 异常，或 `reset.json` 显示资源未释放，先保留该目录的日志、确认目标 PC 没有其他工作，再重启目标 PC、解锁、恢复 HDC/HiShell，然后用新输出目录重跑相应 ID。不要重启运行脚本的 Windows 主机，不删除锁来绕过仍活动的推理进程。目前脚本不自动重启设备；每条都重启会引入开机服务活动、文件缓存变化和人工解锁，需要单独作为冷启动协议记录。

本机 HDC 帮助列出了 `hdc -t <目标设备 ID> target boot` 用于重启目标设备。只有在已保存目标机工作、确认需要完整设备重置后才执行；重启后需要重新解锁。本轮进程隔离采集没有执行该命令，因此不把“每条重启”标为已经验证的流程。

顶层 `index.html` 链接每条报告。每条新增：

- `memory-components.html/.csv/.json`：KV、可见 runtime 张量、embedding 映射、权重候选、prefill/decode feature map、进程 PSS/RSS。
- `engine-memory.csv`、`allocation-timeline.csv`：原始分配/释放台账和按类别的存活分配量。KV 是缓冲区容量，不是已使用 token 对应的有效数据量。
- `engine-events.csv`、`trace-memory.json`：引擎 host span、请求与 token 时间线及内存曲线；不是 NPU 算子执行轨迹。
- `driver-samples.raw`、`driver-samples/`、`driver-memory.csv`、`dma_before.txt`、`dma_after.txt`：目标 1000 ms 的外部 PSS/DMA 采样；实际读取起止时刻保留。
- `reset.json`、`kernel-before.txt`、`kernel-after.txt`：资源释放检查和内核日志快照；失败请求另保留可读取的 HiLog。

`components-overview.html/.csv/.json` 汇总所有已完成用例的分项峰值。可用 `run.ps1 summarize <独立进程采集的顶层目录>` 离线重新生成报告、图（SVG/PDF/PNG）和 Perfetto trace。新采集的图采用沿时间轴排列的密集堆叠柱，旧数据缺少逐映射 PSS 时保留旧版分项峰值图。`clock-alignment.json` 记录外部 `/proc/uptime` 与引擎时钟的对应关系；新 runner 配对读取 uptime 和 monotonic，保存读取窗口与 10 ms 量化误差。旧数据无法消除时钟歧义时会报错而不强行拼接。

**分项不能相加成总内存或画百分比饼图**：KV/张量是 `GetSize` 分配量，embedding 是 mmap 长度，PSS/RSS 是宿主进程物理占用，[fm] 是驱动缓冲区分配量；存在重叠。NPU 权重候选依据本轮创建、卸载后消失的大型匿名 hiaiserver DMA-BUF 推测，不能当作权威权重驻留量。内部 workspace 未暴露时写“未知”，不以 0 或 `RSS − KV` 代替。诊断构建和采样有开销，禁止复用到正常性能模式或加入正式性能对比。

### 沿时间轴可相加的成分图与耗时表

新一轮仍使用 `run.ps1 run --model gemma --isolate-cases --memory-components --keep-going`。每条独立进程重新加载、预热，默认选择 8 场景各 1 条 1K、最多生成 50 token。需要新 runner；旧二进制没有生命周期锚点，不能补造加载到卸载的全程耗时。

- `pss-samples.raw`：runner 与当时可见的 hiaiserver 的完整 smaps / rollup、进程 ID、实际读取起止时间。它可能每条数百 MB，HDC 取回超时已单独扩为 180 秒。
- `pss-composition.csv` 与 `figures/pss-composition.*`：将**同一次 smaps 中各 VMA 的 Pss**按权重文件、原生堆、代码 / 共享库、栈、其他映射互斥归类。每个有效时刻各成分之和等于同次映射 PSS 总和。独立读取的 rollup 只作审计，不强行补平；差额见 `pss-rollup-audit.csv`。统计含共享 HiAI 服务的背景份额，不能声称全部是模型独占。
- `npu-composition.csv` 与 `figures/npu-composition.*`：相对本轮基线新增的 hiaiserver DMA-BUF，逐采样按 inode 去重，再按权重候选、KV 候选、命名 Prefill / Decode feature map、未归属项互斥分组。图内可以相加，**不可与 PSS 图相加**。`npu-runtime-composition.*` 单独放大除权重之外的成分。KV 候选采用台账 GetSize + 4096 的大小及释放周期匹配，权重候选采用大小、生命周期与编译文件大小佐证；均标为推测，不是权威 tensor-to-inode 归属。详情见 `npu-buffer-attribution.json`。
- `dma-peak-composition.json/.csv` 与 `figures/dma-peak-composition.*`：在完整采集窗口中选择新增 DMA 总量最高的同一个有效采样，展示该时刻各成分的 MiB 与百分比；并列峰值取最早采样。饼图放在 NPU 堆叠图之后，分母为该时刻新增 DMA 总量，不混入 PSS、mmap 长度或各成分独立峰值。JSON 保留源 CSV 数据行、采样时间和读取窗口。
- `timing-breakdown.html/.csv/.json`：每条用例的加载、预热、Context 准备、提交、提交到首步间隔、Prefill、Decode、后处理、请求内间隔、Context 收尾、卸载及请求外间隔。仅主阶段可以相加；嵌套 / 并行子项单列，不能重复计入总耗时。主阶段占比以全程为分母，子项以所属阶段为分母。失败时在请求终点裁剪仍在飞的跨度，缺失事件显示“—”。
- `lifecycle.json`：模型加载 / 卸载和预热的设备单调时钟锚点。`records.jsonl` 额外保存 Context 准备与销毁边界；事件明细仍来自 `engine-events.csv`。全程从模型加载开始，不含此前长度对齐和 HDC 传输。

X90 实测的原始 smaps 不覆盖大型 NPU DMA 映射的驻留量；少量 DMA 映射可能仍有非零 Pss。`hidumper --mem` 的 Total 还可能包含单列的 Graph / DMA，因此两个接口不一定是同一口径。不要把 DMA 分配字节直接命名为 KV PSS，也不要把 smaps 中的 0 解读为 NPU 没有使用内存。采样采用顺序读取，图不是全系统原子快照；实际读取耗时及缺测都保留。

`detailed-report.html/.csv/.json` 是新采集的总入口，链接逐条堆叠图、耗时表及 trace。接续或补测目录若含 `collection.json`，离线 `summarize` 按其中 `runs` 记录的实际来源目录汇总，并保留原始 `execution.json` 的中断历史；`collection_note` 解释接续原因，不能把跨轮结果伪装为一次连续批次。

## 测量与验收

- 数据集来源固定：240 条、1K/4K/32K 每档 80 条；SHA-256 为 `fe8f84cf895d5ba1b3efe981e73c1a496d13a75351164ce170b3a7c5f41c1b7d`。`verify_package.py` 校验迁入的文本、媒体、参考文档。原版校验脚本保留在 `references/` 供追溯，不能直接在新布局运行。
- 主机使用目标模型原始 chat template，关闭 thinking；设备调用引擎自身 TokenizerFactory，使用实际部署的 tokenizer 和 model metadata，对消息正文做 UTF-8 边界裁剪/填充。最后一条任务消息保持不变。每条实际输入必须恰好 1024 token，模板 BOS 与引擎 BOS 注入避免重复。算法及最终完整 prompt 保留在 aligned.jsonl。
- 精度与容量保护：编译 KV 容量及 max_io_tokens 必须覆盖 1024+max_tokens+128；不把长输入截断成短输入继续计分。此工具测性能，不判题；当前 Qwen 模型本身的稳定性验收限制仍以模型 README 为准。
- 模型加载一次，独立预热 8 token；正式请求单并发、temperature=0、top_p=1、默认最多 50 token、自然 EOS、无额外 decode guard。每条创建/激活/销毁独立 Context，隔离 KV、PromptCache 和线性状态。修改生成上限会标为自定义协议，报告显示实际值，不与不同生成上限的轮次合并对比。
- 引擎没有公开 cached-token 计数接口：`reported_cached_tokens=null`，不能伪造为服务端已报告 0；缓存证据是成功创建/销毁的唯一 Context 及当前源码契约。
- **可见 TTFT**：GenerateAsync 调用前到首个非特殊且有文本的回调；另报首 token TTFT。E2E 到 RequestWait 返回。模型加载、模板渲染、长度对齐、Context 创建、构建和 HDC 传输均在请求窗口外。这里是原生接口口径，与原交接包 HTTP 端到端结果需分栏比较。
- TG TPS=(completion_tokens−1)/(last_token−first_token)，TPOT 为其倒数换算。至少 16 token、窗口至少 50ms、速度不超过 10000 token/s。C API 会抑制 EOS/stop token 回调，若回调数与 completion_tokens 不同，则记 `unobserved_stop_token` 等原因并置空速度，避免高估。失败和短输出保留，不参与无效速度的聚合。
- 内存采样目标 100ms，使用同一进程的 steady_clock 与请求对齐。整机已用=`MemTotal−MemAvailable`，增量减 tokenizer/模型加载前的基线；另报进程 RSS、进程物理读盘计数。请求首尾快照也纳入峰值，实际采样点数和最大间隔保留。缺失计数为 null，不用 RSS 冒充整机内存，不把申请量当 NPU 驻留量。100ms 采样不能保证捕获更短暂的峰值。
- 部署权重文件统计读取两阶段 `weight/meta.json` 实际引用的文件与 host embedding，按路径去重后累计逻辑文件尺寸；目录内旧权重不计。两阶段各有文件时都计入，这是部署占用口径。清单写入 weights.json；NPU 权重驻留和整图量化类型缺少测量接口时为 null。
- 汇总校验样本 ID 唯一、模型/任务/数据集指纹、时间戳、输入长度、Context 唯一。总体和各场景给出 TTFT P50/P95、TG TPS、TPOT、E2E、整机峰值/增量、速度有效数，以及失败和缺失数。百分位采用线性插值；标准协议 80 条全部成功标为 complete，8 场景各 1 条成功为 smoke_complete，自选用例或自定义生成上限成功为 selection_complete，诊断成功为 diagnostic_complete。失败、缺失或进程异常退出均为 incomplete。

## 输出

入口打印 `RESULTS <目录>`。顶层包含 `plan.json`（精确用例清单）、`execution.json`（执行状态）和 `progress.html`/`progress.json`。单模型报告直接放在该目录；多模型各放在模型名子目录，普通模式另有 `comparison/comparison.html`。诊断模式各模型保留独立报告和底层日志，不生成正式性能对比。

`report.html` 可直接浏览器打开；`report.md` 适合审阅；`summary.csv`、`samples.csv` 可用 Excel 打开；`summary.json` 供脚本复用。`records.jsonl`、`aligned.jsonl`、`memory.jsonl`、`runtime.json`、`baseline.json`、`warmup.json`、`build.json`、`capture.json` 为证据源。重跑 summarize 只重建派生报告，不修改证据。

设备运行使用 `/data/local/tmp/cann-aipc-benchmark.lock` 互斥。若超时或断连，保留锁与设备目录；先检查 owner、runner.pid 和进程状态，确认该轮结束后再清理锁，不能直接绕过。主机正常结束会恢复熄屏超时设置。

设备程序返回非零时尽力采集该进程的 `hilog.txt`。连续运行中遇到失败也会更新可用结果的对比表，不把旧预览留作最终结果；失败记录不参与性能分位数，仍计入失败数。

## 实时进度与连续运行

统一入口自动维护进度，普通模式和诊断模式均可打开顶层 `progress.html`，每 20 秒刷新。终端同时显示已完成请求数；单条请求可能持续数分钟。主机进程和终端需保持运行，页面显示最后更新时间，长时间不更新不能视为仍在正常监控。停止终端可能留下设备进程，应检查设备锁和 runner.pid 后再启动。

旧 `suite.py` 仅保留给已经启动的 Qwen 8 条短测接续使用，新任务直接使用 `run.ps1 run --model ...`。旧套件等待初始短测成功后，可串行执行 Qwen 80 条、Gemma 8 条和 Gemma 80 条；失败停止，范围由原套件参数决定。

加 `--smoke-only` 时只执行两模型各 8 条并生成短测对比。`--resume-monitor` 仅用于后续轮次尚未启动时重启进度监控；先确认原监控进程已停止，设备上的原始短测可继续运行。

```powershell
..\.venv\Scripts\python.exe examples/aipc_benchmark/suite.py --resume-smoke <Qwen短测目录> --reuse-build <已签名构建目录> --out examples/aipc_benchmark/output/my-suite --hdc <hdc.exe路径> --target <设备ID>
```

媒体资源在 `dataset/media/`：HiDream 的三档提示、tokenizer、token trace 补丁，以及 Wan 提示、参数和权重清单。模型权重、运行时、固定 latent 大文件不在本例中，配置清单不等于这些文件已准备好。模型适配完成后单独新增执行器，不纳入本次文本请求数。

参考：[迁入的验收口径](references/upstream-acceptance.md)、[项目 Skill](SKILL.md)。

## 开发验证

```powershell
..\.venv\Scripts\python.exe -m pytest examples/aipc_benchmark/tests -q
```

测试中的数值是临时目录里的合成 fixture，不能当真机成绩。真机报告必须有设备 target、实际生成记录、runtime.json 和 build.json。

# Qwen3.5-0.8B trace 性能与内存分析报告

分析日期：2026-12-01。原始目录：`A:/code/MoE建模/cann_local_lm/examples/x90_models/qwen3_5/output/trace/dialogue-250ms-20261201-115917`。最终版本整理于 2026-12-03；原始 trace 保持不变。

## 主要发现

- 完成 16/16 个请求，全部成功；累计请求墙钟 903.399 s，加载总墙钟 1098.531 ms。每个场景仅重复两次。

- 后端 RunSync 累计 879.965 s，占请求总墙钟 97.41%；它是主机调用等待跨度，不能解读为 NPU 算子纯计算时间。

- 进程 PSS 采样峰值 179.143 MiB，出现在 t=2.844 s 的加载期。服务新增 DMA 峰值 7.423 GiB；模型权重候选峰值 2.801 GiB。两种内存口径不相加。

- 没有卸载开始打点或独立权重卸载 span，无法精确给出权重卸载耗时；末请求至卸载结束的窗口、采样回落和账本释放在下文分开列出。

## 实验口径与可解释范围

同一 X90 设备（3QC0124A24000571），短独立／短三轮／长独立／长三轮各两次。prefill 按 64 token 分块，decode 为 1 token；输出上限 24 token。Context 准备不计入 TTFT；TTFT 从生成提交前到第一个可见 token 回调。模型只加载一次；启动预留约 2 s、请求间 500 ms 留白和卸载后约 2 s 保留时间不属于推理耗时。摘要预先写好，其生成成本不计入。

模型配置摘录：`{"model_type": "qwen3_5", "hidden_size": 1024, "num_hidden_layers": 24, "kv_cache_max_len": 2048, "kv_cache_type": "fp16", "prefill_len": [64]}`。不同采集的 tokenizer、输出、引擎构建和缓存策略不同；本报告描述该次诊断运行。

Qwen3.5 的 4 次 R2 保留 Context／缓冲分配，但 reused_tokens 全为 0。线性注意力路径关闭 prompt cache，每个请求重置线性状态并全量 prefill；不能把 R2 看作缓存命中。输出为 18–24 token，部分因终止标记提前结束。

## 算子适配：实现方式、验证范围与潜在问题

本章补充于 **2026-12-02**，依据本地 converter、Ascend C kernel、2026-11-30 单算子验收和 2026-12-01 native-v6 整图记录。这里的“适配”包括自定义计算 kernel、GE 转换规则、状态接口和编译打包。五类自定义算子已接入整图，native-v6 有成功的 CPU/NPU 生成对照，但记录明确为 **功能冒烟通过、稳定性验收未通过**。本次只补充分析，没有重新编译模型或重跑真机精度测试。[整图说明与历史验收](../../examples/x90_models/qwen3_5/README.md)

### 适配背景与版本口径

本次目标是 Qwen3.5-0.8B 的 24 层文本模型：18 层线性注意力、6 层全注意力，batch=1、prefill=64、decode=1、KV 容量 2048。权重和状态以 FP16 为主，GDN 的 gate 输入及内部累加使用 FP32；视觉路径和其他模型尺寸未包含在验收内。

2026-11-27 的原始编译记录中，`ChunkGatedDeltaRule`、`Conv2DV2`、`L2Normalize`、`SoftplusV2`、`Swish` 分别有 18、18、36、18、60 个节点无法分配执行引擎。后续即使生成了 OMC，也曾有 `Sigmoid`／`SplitV` 共 48 个节点落入 AICPU，使该移动端运行链路无法创建 executor。因此要同时解决“可编译”“可加载”和“数值正确”，不能只检查 OMC 文件是否存在。初始记录位于本地工程 `A:/code/MoE建模/cann_local_lm/examples/x90_models/qwen3_5/reports/initial-bringup.md` 与 `examples/x90_models/qwen3_5/reports/initial-operator-audit.json`，现已归档到本仓库。

下表的节点数来自 **native-v6 最终 OMC 审计**，不是原始导出图，也不是 trace 中的执行次数。两个图各有 150 个五类自定义算子节点；prefill / decode 的 AIcoreEngine 节点总数分别为 1081 / 967，`cpu_nodes=[]`，状态输入接口检查通过。GE_LOCAL、RTS 还有常量、数据和控制节点；“无 AICPU 回退”不表示 tokenizer、embedding 查表或采样等主机工作消失。[native-v6 审计与验收 JSON](../../examples/x90_models/qwen3_5/reports/2026-12-01.json)

采集保存了引擎二进制和插桩源码摘要，但没有记录可与 native-v6 审计逐一核对的 OMC SHA256。因此本章说明该工程 native-v6 的实现与验收证据，不声称已对 trace 实际加载的 OMC 完成逐字节版本绑定。部分 11-30 README 的“尚未接入整图”是当时状态，不能覆盖 12-01 的后续验收；同样，早期单算子通过也不能代替后续修改的回归。

### 五类自定义计算算子

| 原始算子／作用 | X90 实际节点；prefill / decode 数量 | 适配方式 | 支持边界与注意事项 |
|---|---|---|---|
| Gated Delta Rule：线性注意力状态更新 | `ChunkGatedDeltaRule`；18 / 18 | 保留生产 GE 名称、输入顺序和 `scale_value` ABI，新增 X90 Ascend C kernel、Host shape/dtype 推导及 tiling。每个 head 分配一个 block，共 16 个 block；每次驻留 16 行 FP32 state，按有效 token 递推。 | 仅 B=1、H=16、Dk=Dv=128、T=1/64、ND 连续布局。Q/K/V/beta/state 为 FP16，g 为 FP32，长度为 INT32。名称中有 Chunk，但当前 prefill 不是并行分块算法。 |
| SiLU / Swish：门控与激活 | `X90Swish`；60 / 60 | converter 将 `aten.silu` 指向自定义节点；kernel 以 FP32 实现 `x / (1 + exp(-x))`，回写原 dtype。256 元素一块，尾部用 DataCopyPad。 | 支持静态正维度 FP16/FP32；已覆盖非整块尾部及大幅正负有限输入，不能推广为所有特殊浮点输入均已验收。 |
| SoftplusV2：生成 GDN 衰减 gate | `X90Softplus`；18 / 18 | 使用稳定形式 `(max(z,0) + log1p(exp(-abs(z)))) / beta`，z=beta*x；当 z 严格大于 threshold 时返回 x。小 e 分支使用 `e-e²/2+e³/3` 近似 log1p(e)，避免小值消减。 | FP16/FP32，beta 必须有限且大于 0，threshold 必须有限。此处保留 FP32 计算对 gate 精度重要。 |
| L2Normalize：GDN 的 Q/K 归一化 | `X90L2Normalize`；36 / 36 | 实现 `x * rsqrt(sum(x*x) + eps)`；FP32 平方和与 ReduceSum，Rsqrt 后做两次牛顿修正。epsilon 加在平方和上，不能改成 max(sum,eps)。 | 归约轴宽度最多 256，支持正负轴和非末轴；当前模型为 D=128。Host 设置单 block，非末轴使用标量访问，属于正确性优先实现。 |
| Conv2DV2 所承载的逐通道 Conv1D | `X90DepthwiseConv1D`；18 / 18 | converter 识别 `[B,C,L]` 输入、`[C,1,4]` 权重、groups=C，转为直接四路 FP32 乘加，支持可选 bias、边界补零及非对齐长度输出。 | 仅 kernel=4、stride=dilation=1、padding=0/3；不是通用 Conv2D 替代。因果截断、历史拼接和 Conv 状态截取由模型层共同完成。 |

这五类中，GDN 使用 vendor `cann_local_lm_x90_gdn`，另外四类使用 `cann_local_lm_x90_simple`。工程中的自定义 Add 是单算子开发起点；native-v6 审计显示模型使用普通 `Add`，不能把 `X90Add` 也列成此次整图实际使用的自定义节点。四种简单算子与 GDN 的 Host 都声明其自身 workspace 为 0；这不代表整图 backend 不需要 workspace。

对应实现：[GDN 接口契约](../../operators/x90/gated_delta_rule/README.md)、[GDN kernel](../../operators/x90/gated_delta_rule/op_kernel/chunk_gated_delta_rule.cpp)、[GDN Host](../../operators/x90/gated_delta_rule/op_host/chunk_gated_delta_rule.cpp)、[四算子 GE 适配器](../../cann_local_lm/converter/export/ge_converters/_x90_simple_ops.py)、[共享 kernel](../../operators/x90/common/simple_kernel.h)、[共享 Host](../../operators/x90/common/simple_host.h)。

### GDN 状态、精度和短 prefill 的适配

Q/K 在调用 GDN 前已分别 L2 归一化，kernel 不重复做归一化。Qwen 的 scale 是 `1/sqrt(128)`。模型侧 recurrent state 的最后两维为 Dk×Dv，算子 ABI 要求 Dv×Dk，调用前后分别做转置；当前两维长度相同并不意味着可以省略语义上的转置。

每个有效 token 的数学顺序如下；S 是 Dv×Dk 状态，g 为对数衰减量：

| 次序 | 运算 |
|---|---|
| 1 | `S_decay = exp(g) * S` |
| 2 | `delta = beta * (v - S_decay @ k)` |
| 3 | `S_new = S_decay + delta[:,None] * k[None,:]` |
| 4 | `out = S_new @ (scale * q)` |

kernel 在一次调用内用 FP32 保存和更新 state，输出及 final_state 才回写 FP16。因此一次 T=64 和连续 64 次 T=1 的 state 舍入边界不同，不应要求逐位一致。验收使用独立 recurrent oracle，并按调用边界进行 FP16 舍入；仓内融合 CPU fallback 仍有忽略显式 scale、final_state dtype 与 fake 声明不一致的问题，不宜作为唯一标杆。[融合 CPU fallback](../../cann_local_lm/models/fused_ops/chunk_gated_delta_rule.py)

**尾块不能把 padding 当成有效历史。** 旧图固定推进 64 步，并截取补齐块末尾的 Conv state。历史 17-token 复现中，有效位置输出误差只有 5.96e-8，但下一步 decode 最大绝对误差达到 0.450613，说明仅比当前输出会漏掉状态错误。修正后，wrapper 从已有 `output_pos + 1` 得到本块 `actual_seq_lengths`；GDN 只推进有效 token，无效输出置零，长度为 0 时保持原 state；Conv state 按真实末位置动态 Gather，固定偏移使用 INT32 常量，避免 Range 回退。旧 OMC 必须重新导出编译才能得到这一修复。[短输入修复记录](../../examples/x90_models/qwen3_5/reports/2026-11-30.json)；[export wrapper](../../cann_local_lm/models/qwen3_5/export_wrapper.py)；[模型状态更新](../../cann_local_lm/models/qwen3_5/modeling_qwen3_5.py)

全注意力层实际编号为 3、7、11、15、19、23；导出后需要把紧凑列表下标重命名为真实层号，并将线性状态命名为 `conv_state_in_layer_<层号>` 和 `rstate_in_layer_<层号>`。重命名在 TorchAir 优化后统一作用于图签名、张量表和 GE 连接，避免后续优化恢复旧名字。否则引擎会绑定错 KV，或无法识别线性状态。这是运行接口适配，不是新增计算算子。

### 转换规则与内置算子兼容修正

| 原路径／问题 | 实际适配 | 证据和代价 |
|---|---|---|
| Sigmoid 落入 AICPU | `aten.sigmoid → ForeachSigmoid([x])[0]`，补齐输出静态 shape/dtype | native-v6 每图 24 个 ForeachSigmoid；兼容小图有真机对照。 |
| SplitV 落入 AICPU | split / split_with_sizes 使用已知静态输出大小，拆成 slice | 动态 split 不在此规则支持范围；切片还需应用下面的对齐修正。 |
| StridedSliceV2 融合及未知 shape 路径不适配 | 使用非 V2 StridedSlice、INT32 参数并预填输出 shape | 保留能安全执行的切片；不能认为所有 StridedSlice 都必须替换。 |
| 非 32 字节对齐行跨度的切片出现错误值 | 对满足触发条件的静态切片改为 GatherV2 + 常量索引 | 历史最小复现最大误差从 8.189667 降至 0；不是卷积 kernel 本身的必然错误。 |
| 非对齐历史拼接 ConcatD 出现错误值 | 将拼接轴转到 axis 0，连续拼接后再逆转置；普通 cat 映射 ConcatD 而非 ConcatV2 | 最小复现最大误差从 21.734375 降至 0。新增 Transpose / Gather 会增加图节点及搬运工作。 |
| 普通矩阵乘、旋转与标量乘的目标实现差异 | mm/matmul → MatMulV3，高维路径 → BatchMatMulV3；RotaryMul → RotaryPositionEmbedding；标量 Muls → Const + Mul | 属于 Kirin converter 规则；native-v6 实际每图有 187 个 MatMulV3、12 个 RotaryPositionEmbedding，审计中没有 BatchMatMulV3。 |
| KV scatter 前的 TensorMove 不适配 | 直接发 ScatterNdUpdate，并标记副作用防止节点被裁剪 | 依赖现有可变 KV 缓冲语义，扩展其他调用路径时仍需验证 alias 和更新顺序。 |
| Transpose 输出被误判为未知形状 | converter 显式填写静态输出 shape/dtype | 减少意外落入不适用执行路径的机会。 |

全部规则见 [Kirin/X90 converter](../../cann_local_lm/converter/export/ge_converters/_kirin_converter_patches.py)。首次 native-v4 整图虽然返回成功，仍产生错误文本；修正非对齐 ConcatD / StridedSlice 后，第一层隐藏状态余弦相似度从 **0.698270** 升至 **0.9999929**。这是具体数值故障及修复证据，不能推广为所有形状的内置算子都错误。[第一层诊断和最小复现](../../examples/x90_models/qwen3_5/reports/2026-12-01.json)

还对使用标量 GetValue 的 L2/Conv kernel 输入，以及 GDN 的长度输入增加 DataCacheCleanAndInvalid；它们需要处理 GE 复用 GM 缓冲、上游 DMA/vector 写入与标量 DCache 不一致的问题，并保留 DMA/vector/scalar 间显式同步。该修正不等于下文的偶发旧 logits 问题已经解决。

### 编译、部署与已有验证

转换阶段只针对 KirinX90 启用上述专用替换；编译阶段通过 `ASCEND_CUSTOM_OPP_PATH` 加载 GDN 和四算子 vendor。X90 编译器设置 `must_keep_origin_dtype`，避免 gate 等 FP32 路径被意外降精度，并禁用 operator compiler cache，避免修改 kernel 后误用旧缓存。两份 OMC 都要通过最终执行引擎和状态输入名审计。部署还必须携带同次编译的完整移动端权重文件，不能只按 FileConstant 索引打包。[编译脚本](../../examples/x90_models/qwen3_5/compile.sh)；[编译器选项](../../cann_local_lm/converter/export/csrc/tools/compile_main.cc)

| 验证层级 | 已有记录 | 不能据此推导的结论 |
|---|---|---|
| 11-30 四个简单算子 | 19 组 GE 小图 + 4 组生产 EPAIR 用例，合计 23 组真机通过；报告最大绝对误差 FP16 为 1.2207e-4、FP32 为 2.3842e-7 | 不代表任意形状、长序列和完整模型均已正确；当前共享 kernel 已有后续修改。 |
| 11-30 GDN | 11 组真机通过，含连续 decode、连续 prefill、37 个有效 token、零长度、零 scale、可选 g 和 prefill→decode；输出／状态最大绝对误差分别 3.0518e-5／4.8828e-4 | 这是该版本的有限输入集结果，不能当作最坏误差上界。 |
| 12-01 GDN / 第一层回归 | cache refresh 后 12 组 GDN 回归通过；真实第一层 GDN 输入的输出／状态误差约 7.6294e-6／8.5163e-4；第一层 hidden 余弦 0.9999929 | 输入分布与状态舍入边界不同，误差不能直接与随机单算子测试横比。 |
| 12-01 native-v6 整图 | 64-token 完整块、17-token 短输入和 117-token 跨块均有与 CPU 一致的 16-token 贪心结果；跨块三次独立复测共六次同步／异步生成匹配 | 首次跨块同步生成曾失败，稳定性仍未通过；短输入首 logits 余弦约 0.98578，token 一致也不等于 logits 高精度。 |
| 本报告 12-01 性能 trace | 16/16 个请求返回成功，能完成多轮业务场景 | 这轮不是逐算子精度验收，也没有新的逐步 CPU logits 对照。 |

单算子原始摘要：[四算子验收](../../operators/x90/test/reports/2026-11-30-simple-ops.json)、[GDN 验收](../../operators/x90/test/reports/2026-11-30-gdn.json)。整图与后续回归：[12-01 验收](../../examples/x90_models/qwen3_5/reports/2026-12-01.json)。本章源码口径为仓库提交 `332e18a140b78f673982477ef72922c38daef8aa` 中的实现；历史实测版本以各验收摘要记录为准。当前 GDN 和共享 kernel 已有后续修改，不能直接套用 11-30 的通过结论。

### 已知问题、潜在风险与性能影响

| 类型 | 问题及证据边界 | 后续处理方向 |
|---|---|---|
| **已发生，根因未解决** | native-v6 首次跨块同步 decode 第 5 步（从 0 计数）整段 logits 与前一步逐字节相同，重复输出 designed。与正确异步运行对比，41 个已 dump 输入和 36 个线性状态输出相同，但当时没有 dump KV，不能归因到某个自定义算子。三次复测未重现，验收仍为 false。 | 补全 KV、logits 写回及同步证据，保留失败样本，做更多独立进程和长序列稳定性测试。 |
| **代码确认的实现限制** | GDN prefill 按 token 串行、逐行归约并频繁同步；L2 单 block；Conv 使用标量读取和四路累加，Softplus 部分分支使用标量访问。它们是正确性基线，未完成系统性能优化。 | 优先做算子级 profiling，再评估 GDN 分块并行、L2 多 block、Conv 向量化及减少同步；必须复验状态和数值精度。 |
| **可推断的额外开销，尚未量化** | 对齐修正增加 Transpose / Gather；每个 64-token prefill 块会执行 18 层 GDN 和其他适配算子。现有 trace 只记录整图 RunSync，没有 NPU 算子时间。 | 可以把这些实现列为性能调查对象，不能声称其解释了 RunSync 的某个百分比，或断言 GDN 已被证实为首要瓶颈。 |
| **数值与覆盖边界** | FP32 内部计算后回写 FP16 的状态会在多次调用间积累舍入；当前整图生成对照仅覆盖 16 个贪心 token。形状只覆盖 B=1、T=1/64，GDN 还固定 head/dim；BF16、更大模型、动态形状、长上下文和视觉输入未获同等验收。 | 测试真实长度 0/1/短于 Conv 窗口/63/64/跨块、多步状态链与长生成；改变形状或 dtype 后重新做契约、编译和真机验证。 |
| **运行时数据契约** | GDN Host 检查 shape/dtype，但实际长度值由调用方保证 `0 <= L <= T`；kernel 未对越界长度报错。负值可能表现为不推进，过大值可能推进整个分配块，不能把这种行为当作合法输入支持。 | 在图或提交边界检查实际长度，覆盖错误值拒绝测试；保持 output_pos 与有效 token 一致。 |
| **缓存／会话集成限制** | 当前线性注意力路径关闭 prompt cache；保留 Context 只保留缓冲分配，不会复用前缀计算。恢复会话需要同时恢复 KV、Conv 和 recurrent 状态。 | 不能只打开缓存开关；需要完整状态快照／恢复、失败回滚及跨会话隔离验证。 |
| **构建与验收版本风险** | 自定义 OPP、converter、Host ABI 和 OMC 必须配套；当前 GDN 和共享 kernel 的 SHA256 已与 11-30 初始单算子摘要不同。 | 每次变更 kernel 后重新编译并审计 OMC，记录最终 OMC／权重／OPP／引擎哈希，重跑相关状态链与整图回归。 |

另有一次兼容小图在输出逐元素正确后以 exit=139 退出，历史栈指向系统库 AppEventProxy／locale 初始化与退出阶段；三次重试正常。这只是系统库退出竞态的线索，不是已证明的自定义 kernel 故障，也不应把正确输出掩盖异常退出。该记录与偶发旧 logits 是两个独立问题。

结合前文性能数据，Qwen 的长输入 prefill 明显偏慢，而 decode 单步仍快于本轮 Gemma。串行 GDN 等实现提供了可检验的优化假设，但设备负载、采样干扰和缓存策略也影响 RunSync；需要算子级实测才能区分。算子支持表中的节点数不能直接换算为耗时占比。

## 加载、权重与清理

| 打点 / 阶段 | 耗时 ms | 解释 |
|---|---|---|
| model.load.begin → end | 1,098.531 | 端到端加载墙钟 |
| load.graph_and_tensors / load_prefill | 310.342 | 主机实测跨度 |
| load.tokenizer / setup | 638.841 | 与模型加载并发，不能相加 |
| load.weights / load_prefill | 350.019 | 主机实测跨度 |
| load.model / load_prefill | 660.382 | 父跨度，包含子阶段 |
| load.graph_and_tensors / load_decode | 118.016 | 主机实测跨度 |
| load.weights / load_decode | 317.171 | 主机实测跨度 |
| load.model / load_decode | 435.202 | 父跨度，包含子阶段 |
| load.embedding / setup | 0.076 | mmap 建立／元数据；不代表全表驻留 |
| load.pipeline / setup | 1,096.843 | 父跨度，包含子阶段 |

两个 load.weights 子跨度之和为 667.190 ms，包含后端加载接口及该跨度内诊断；不等于冷盘读取带宽测量。未控制 OS 文件缓存，因此不能认定为冷启动。Tokenizer 在另一线程并行加载，不能加到 pipeline 总时长上。

| 权重相关量 | MiB | 性质 |
|---|---|---|
| load_prefill 编译权重文件 | 1,499.111 | 文件有效载荷；不等于物理驻留 |
| load_decode 编译权重文件 | 1,499.107 | 文件有效载荷；不等于物理驻留 |
| embedding.mapped | 485.000 | 映射长度；不等于已驻留 PSS |
| DMA 权重候选峰值 | 2,868.477 | 大小与生命周期归类；缺少 tensor→inode 直接证据 |

末请求在 t=914.481291 s 结束，卸载结束标记在 t=915.450362 s，两者相隔 **969.071 ms**。该窗口含末请求结果/句柄销毁、固定 500 ms sleep、Context / Executor 销毁及调度等。扣除固定 500 ms 后为 **469.071 ms**，只是其余清理和调度开销的合并上界，不能标成权重卸载耗时。

源码分配账本 193 次分配全部配对释放，退出遗留 0；这仅证明已观测对象闭合，不能覆盖后端隐藏池或证明全系统无泄漏。卸载后最后 DMA 快照：权重候选 0.000 MiB，已归类合计 0.000 MiB，未归属 4.387 GiB。

![加载和清理窗口](qwen-lifecycle.png)

## 推理阶段性能

| 互斥顶层项 | 累计 s | 占请求墙钟 |
|---|---|---|
| Prefill scheduler.step | 389.619 | 43.1% |
| Decode scheduler.step | 491.093 | 54.4% |
| CPU sample.total | 20.784 | 2.3% |
| 其余请求墙钟余量 | 1.902 | 0.2% |

上表相加等于累计请求时长 903.398697 s。Prefill / Decode 内含 forward、assemble 和 backend.run_sync；sample.total 在 scheduler.step 之外。不能再次叠加 RunSync 或父子事件。其余项由请求总墙钟减去三类互斥跨度得到，包含提交、排队、后处理及打点间隙。

| 场景（n=2） | 输入 / 复用 / prefill token 均值 | 块数 | 输出均值 | TTFT s | Prefill s | Decode s | Decode ms/步 | 总时长 s |
|---|---|---|---|---|---|---|---|---|
| 短独立 | 52.0/0.0/52.0 | 1 | 19.0 | 4.304 | 4.188 | 25.845 | 1,435.9 | 30.859 |
| 短对话 R1 | 52.0/0.0/52.0 | 1 | 20.0 | 5.096 | 4.976 | 26.471 | 1,393.2 | 32.338 |
| 短对话 R2 | 108.0/0.0/108.0 | 2 | 24.0 | 9.102 | 8.934 | 36.436 | 1,584.2 | 46.758 |
| 短对话 R3（摘要） | 68.0/0.0/68.0 | 2 | 24.0 | 8.313 | 8.201 | 34.445 | 1,497.6 | 43.897 |
| 长独立 | 354.0/0.0/354.0 | 6 | 24.0 | 39.624 | 39.371 | 39.642 | 1,723.6 | 80.810 |
| 长对话 R1 | 354.0/0.0/354.0 | 6 | 24.0 | 47.295 | 47.048 | 33.948 | 1,476.0 | 82.866 |
| 长对话 R2 | 429.0/0.0/429.0 | 7 | 18.0 | 58.066 | 57.795 | 21.265 | 1,250.9 | 80.589 |
| 长对话 R3（摘要） | 132.0/0.0/132.0 | 3 | 24.0 | 24.430 | 24.297 | 27.494 | 1,195.4 | 53.583 |

![逐请求阶段分解](qwen-performance.png)

| 观测分布 | n | 平均 ms | P50 ms | P95 ms | 最小 ms | 最大 ms |
|---|---|---|---|---|---|---|
| Prefill chunk | 56 | 6,957.484 | 7,140.682 | 9,614.772 | 2,750.963 | 11,500.372 |
| Decode step | 338 | 1,452.939 | 1,403.516 | 1,932.374 | 688.526 | 2,236.685 |
| 可见 token 间隔 ITL | 330 | 1,508.673 | 1,442.773 | 2,006.489 | 726.870 | 2,313.656 |

Decode 执行吞吐 = 步数 / scheduler.step 累计时间 = 0.688 step/s；它不含 CPU 采样和其他间隙。ITL 用 memory-tokens.csv 中 index>0 的回调间隔计算，排除 TTFT，也不含不可见终止 token。P95 是本次观测点的描述性分位数，非重复实验置信区间。

| 细分事件（包含关系，勿求和） | 累计 ms |
|---|---|
| tokenizer.encode | 1,024.549 |
| context.create | 275.868 |
| context.set | 113.590 |
| embedding.fill | 62.125 |
| embedding.identity | 0.064 |
| forward.assemble | 27.747 |
| forward.diagnostics_before | 321.610 |
| forward.diagnostics_after | 2.191 |
| sample.total | 20,784.047 |
| sample.top_k | 17,077.465 |
| sample.softmax | 2,227.824 |
| sample.logits_convert | 1,148.867 |
| linear_state.reset_lane | 19.821 |

CPU sampling 中 top_k 占 82.2%。整个进程在请求期间累计 user+system CPU 时间 44.727 s（不含 hiaiserver），不能以客户端 CPU 占用低推断 NPU 利用率。

## 内存随时间变化与峰值

![全程内存时间轴](qwen-memory.png)

| 指标 | 峰值 MiB | 首次达到峰值 t/s | 定位 |
|---|---|---|---|
| 服务新增 DMA 总量 | 7,600.969 | 641.314 | 1936.json |
| 已归类 DMA 合计 | 2,974.508 | 3.229 | 0219.json |
| 权重候选 | 2,868.477 | 2.939 | 0218.json |
| KV 候选 | 24.047 | 3.229 | 0219.json |
| Conv 状态候选 | 0.914 | 2.414 | 0216.json |
| Recurrent 状态候选 | 9.070 | 2.414 | 0216.json |
| Prefill feature map | 47.000 | 2.179 | 0215.json |
| Decode feature map | 25.000 | 2.939 | 0218.json |
| 未归属 DMA | 4,626.461 | 641.314 | 1936.json |
| 进程总 PSS | 179.143 | 2.844 | 0218.json |
| 匿名页 PSS | 173.555 | 2.844 | 0218.json |
| 文件页 PSS | 23.859 | 548.614 | 1746.json |
| SwapPss | 4.496 | 781.864 | 2218.json |

各分项峰值可能发生在不同时间，不能将这些峰值相加为总峰值。服务新增 DMA 是相对启动前基线新增的 hiaiserver inode，包含未归属缓冲；不等于模型独占内存。PSS 仅含测试客户端进程，不包括 hiaiserver CPU 内存和系统文件缓存。Feature map 不等于全部 workspace。

| 时间窗口 | DMA 点数 | PSS 点数 | PSS 峰值 MiB | 已归类 DMA 峰值 MiB | 未归属峰值 MiB |
|---|---|---|---|---|---|
| load | 4 | 4 | 179.143 | 2,950.461 | 133.406 |
| prefill | 856 | 858 | 98.138 | 2,974.508 | 4,626.461 |
| decode | 1329 | 1331 | 100.508 | 2,974.508 | 4,625.449 |
| post_unload | 11 | 4 | 14.984 | 0.000 | 4,492.051 |

上述阶段归属按采样时间点是否落在加载或 scheduler.step 区间计算。DMA 使用读取窗口中点，PSS 使用其采样时间；读取是非原子的，因此边界附近仅作近似阶段关联。卸载后缺失的 PSS 保持缺失，未填为零。

| 源码账本类别 | 有效载荷 / 映射峰值 MiB |
|---|---|
| tensor.buffer | 1.202 |
| linear.conv.buffer | 0.844 |
| linear.recurrent.buffer | 9.000 |
| embedding.mapped | 485.000 |
| kv.buffer | 48.000 |

每个 Context 的 KV 有效载荷 24.000 MiB；新旧 Context 切换时出现 11 次重叠，事件峰值 48.000 MiB。完整双份峰值仅持续 0.715–2.456 ms；250–402 ms 采样很容易漏掉，所以源码事件峰值比周期采样峰值更能反映这种短时占用。

## 采样质量、时序漂移与局限

相同 long_single 输入的两次 prefill 为 34.141 / 44.602 s，第二次相对第一次变化 +30.6%。各请求有明显运行间波动；仅两次平均不足以建立稳定基线。

目标间隔 250 ms；图表窗口内实际平均 401.788 ms，最小 210 ms，最大 730 ms。DMA 2294 点、有效 PSS 2284 点；采样器跳过 1397 个截止时间，单次读取最长 350 ms。周期采样峰值是已观测下界，未覆盖瞬时真实上界。

Qwen 本轮平均间隔未达到目标，后期存在约 500 ms 采样段；不能将文件名中的 250ms 当作实际等间距。未归属 DMA 显著增大且卸载后持续存在，客户端也出现 SwapPss；这些说明采集环境存在干扰线索，但没有证据将 RunSync 变慢直接归因于其他客户端、换页或热降频。

![性能漂移与采样环境](qwen-drift.png)

耗时包含详细打点和内存采集的干扰。trace 没有内核调度、NPU 内部算子或全服务执行轨迹，不能据此定位到某个 NPU 算子、算力或带宽瓶颈。Qwen 的时钟已按采集证据校准为 monotonic，不能直接使用与其相差约 1700 s 的 boottime；本报告统一相对 process.start 对齐。

## 优化优先级

- 优先在负载隔离、温度／频率可记录的条件下复测 RunSync：先关闭高频内存诊断测稳定时延，再独立采集内存；本次主导项位于后端调用等待跨度。

- 评估线性注意力状态与 KV 一起安全保存／恢复的缓存方案，先验证正确性；不能仅打开缓存开关。R2 全量 prefill 是长对话 TTFT 的主要结构性成本。

- top_k=1 的 CPU 采样占用可进一步检查是否能走与现有语义一致的 argmax 快路径；它是次要优化项，不能解决主体 RunSync 时延。

- 增补 model.unload.begin、逐图权重释放和 Executor 销毁 span，并记录 tensor→DMA inode／后端 workspace 归属，补齐卸载耗时与物理内存证据。

## 复核与逐请求明细

重新读取原始事件，逐请求核对 Prefill、Decode、RunSync、Sampling 与已有 CSV 一致；检查 DMA/PSS 分项之和、分配释放配对、源码账本峰值及 trace 时钟原点。全部通过。

| ID | 场景/重复 | 入/复用/出 token | TTFT ms | Prefill ms | Decode ms | Sampling ms | 其他 ms | 准备 ms | 总时长 ms |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 短独立/0 | 52/0/19 | 4,100.994 | 3,970.959 | 24,779.812 | 779.789 | 91.613 | 11.052 | 29,622.173 |
| 2 | 短独立/1 | 52/0/19 | 4,506.792 | 4,404.341 | 26,911.020 | 710.580 | 70.184 | 30.755 | 32,096.125 |
| 3 | 短对话 R1/0 | 52/0/19 | 4,804.132 | 4,681.237 | 25,551.272 | 759.559 | 70.009 | 28.948 | 31,062.077 |
| 4 | 短对话 R2/0 | 107/0/24 | 8,554.288 | 8,408.518 | 36,911.298 | 954.868 | 102.705 | 0.658 | 46,377.389 |
| 5 | 短对话 R3（摘要）/0 | 68/0/24 | 7,274.618 | 7,152.545 | 33,868.990 | 920.793 | 70.498 | 30.888 | 42,012.826 |
| 6 | 短对话 R1/1 | 52/0/21 | 5,388.586 | 5,270.539 | 27,390.598 | 872.589 | 80.696 | 20.558 | 33,614.422 |
| 7 | 短对话 R2/1 | 109/0/24 | 9,650.491 | 9,460.394 | 35,960.668 | 1,606.956 | 110.274 | 4.855 | 47,138.292 |
| 8 | 短对话 R3（摘要）/1 | 68/0/24 | 9,350.409 | 9,248.747 | 35,021.952 | 1,458.242 | 52.204 | 41.918 | 45,781.145 |
| 9 | 长独立/0 | 354/0/24 | 34,415.400 | 34,140.661 | 39,850.491 | 1,612.563 | 168.033 | 46.293 | 75,771.748 |
| 10 | 长独立/1 | 354/0/24 | 44,832.935 | 44,601.588 | 39,434.086 | 1,648.458 | 163.665 | 38.966 | 85,847.797 |
| 11 | 长对话 R1/0 | 354/0/24 | 42,541.929 | 42,299.662 | 38,324.184 | 1,570.052 | 187.702 | 28.405 | 82,381.600 |
| 12 | 长对话 R2/0 | 429/0/18 | 52,937.369 | 52,666.110 | 22,201.498 | 1,298.155 | 201.570 | 1.300 | 76,367.333 |
| 13 | 长对话 R3（摘要）/0 | 132/0/24 | 23,595.138 | 23,441.993 | 27,704.256 | 1,637.928 | 73.814 | 46.585 | 52,857.991 |
| 14 | 长对话 R1/1 | 354/0/24 | 52,048.494 | 51,796.850 | 29,572.163 | 1,795.334 | 185.297 | 36.083 | 83,349.644 |
| 15 | 长对话 R2/1 | 429/0/18 | 63,195.393 | 62,923.657 | 20,328.315 | 1,344.270 | 214.174 | 0.949 | 84,810.416 |
| 16 | 长对话 R3（摘要）/1 | 132/0/24 | 25,265.408 | 25,151.294 | 27,282.753 | 1,813.911 | 59.761 | 45.379 | 54,307.719 |

原始证据：memory-events.csv、memory-metrics.csv、memory-tokens.csv、memory-memory.csv、memory-clock.csv、memory-composition-250ms.csv、deployed-model.json、profile_dialogue.cpp 与 global-trace.json。完整原始目录见报告开头。


### 原始证据校验值

以下 SHA256 为本次分析记录的原始文件校验值；文件位于报告开头所列采集目录。

| 文件 | SHA256 |
|---|---|
| `capture.json` | `5de5a0ee059e81386276988f193fe094baf391ddca2eb50f93eb490e15108f03` |
| `deployed-model.json` | `74e916af288a7a59205a653467a5169266c4c8213a373ab6494906b4d89a60fa` |
| `global-trace.json` | `6209d9073684000d6f00a80a3100543fd27d9f9bbb5c8df12b546db2b79cee03` |
| `memory-events.csv` | `12970daf9661435f444b7f8e400be8a0d3444100fdf386affe8bd82bab3ab5db` |
| `memory-metrics.csv` | `0b4495e95250ace50d4d52e4c10f81da349badf0b7f622264977baaf63b8ea41` |
| `memory-tokens.csv` | `7de5774241be22f88bf8add9353649a636f47b609f8b9189017ab5975b05b4f7` |
| `memory-memory.csv` | `07ae3092019242ca56151a1f88cf4aa085820978e1aff767236a2011ae73bfc3` |
| `memory-clock.csv` | `8e05003a929b68c24a7a54b314d0dc226dd77353842bac2bfd2c52eb9c72c440` |
| `memory-composition-250ms.csv` | `61de1d9f0ea6483e1be6dcf4735ea7a4b18ecc77e5a275ee3ecbfa71558c53f6` |
| `profile_dialogue.cpp` | `14951b8feebf7abf8a3c305a37b9c95999b0fe6fbb183d88419e2801eb42f84f` |

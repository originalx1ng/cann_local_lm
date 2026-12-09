"""Create the Qwen profiling report from validated measured artifacts."""
import csv
import json
import sys
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def report(root):
    root = root.resolve()
    capture = json.loads((root/'capture.json').read_text(encoding='utf-8'))
    stamp = capture['job'].split('-')[-2]
    capture_date = f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}'
    rows = read_csv(root/'request-analysis.csv')
    means = read_csv(root/'comparison-means.csv')
    memory = json.loads((root/'memory-summary.json').read_text(encoding='utf-8'))
    composition = json.loads((root/'memory-composition-summary.json').read_text(encoding='utf-8'))
    validation = json.loads((root/'validation.json').read_text(encoding='utf-8'))
    sampler = json.loads((root/'sampler-stats.json').read_text(encoding='utf-8'))
    snapshots = read_csv(root/'memory-composition-250ms.csv')
    clocks = read_csv(root/'memory-clock.csv')
    start_us = int(clocks[0]['monotonic_us'])
    unload_s = (int(next(r for r in clocks if r['event']=='model.unload.end')['monotonic_us'])-start_us)/1e6
    after_unload = [r for r in snapshots if float(r['dma_elapsed_s']) > unload_s]
    unknown_peak = max(snapshots, key=lambda r:int(r['unattributed_bytes']))
    names = dict(short_single='短独立', short_dialogue_r1='短对话首轮',
                 short_dialogue_r2='短对话第二轮：保留 Context', short_dialogue_r3='短对话第三轮：摘要＋新 Context',
                 long_single='长独立', long_dialogue_r1='长对话首轮',
                 long_dialogue_r2='长对话第二轮：保留 Context', long_dialogue_r3='长对话第三轮：摘要＋新 Context')
    def link(name, title=None):
        return f'[{title or name}]({(root/name).as_posix()})'
    text = ['# Qwen3.5-0.8B：推理 trace 与内存采集', '',
            f'采集目录：`{root.name}`；{capture_date}；Kirin X90、FP16、prefill=64、decode=1、KV 容量 2048。', '',
            f"引擎版本：`{capture.get('engine_git_head', '见 source-provenance.json')}`。本轮没有重新导出模型图或权重。`model.unload.begin/end` 覆盖最终 Context 与 Executor 销毁；新版 `load.weights` 不含独立的 `load.weight_inventory`，与旧数据比较时需统一口径。", '',
            f"本轮实际执行 {validation['requests']}/16 次请求，成功 {validation['successful_requests']} 次，失败 {len(validation['failed_requests'])} 次，共 {validation['contexts']} 个 Context。失败记录：`{json.dumps(validation['failed_requests'],ensure_ascii=False)}`。", '',
            '沿用 Gemma 的真实任务文本和计划顺序：短独立 ×2 → 短三轮 ×2 → 长独立 ×2 → 长三轮 ×2。模型加载一次。聊天模板改为 Qwen，关闭 thinking；top_k=1、seed=99，最多输出 24 token，可正常提前结束。第二轮拼入首轮真实输出；第三轮使用预写事实摘要并重建 Context，不计摘要生成成本。', '',
            '**当前引擎主动关闭线性注意力模型的 prompt cache。** `pipeline_executor.cpp` 中的 `SetEnabled(!(state_pool_ && state_pool_->NumLinearLayers() > 0))` 决定此行为。本轮保留原有功能，只增加观测；第二轮沿用 Context 和 KV 分配，但不复用已计算的 token，仍全量 prefill。线性状态在新序列开始时清零。因此这不是缓存命中/未命中的 A/B 性能实验。', '',
            '## 请求与阶段性能', '',
            '| 场景（各计划两次） | 输入 token | 复用 token | Prefill 块数 | 输出 token | TTFT（ms） | 总时长（s） | status（0=成功） |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for case in dict.fromkeys(r['case'] for r in rows):
        group = [r for r in rows if r['case']==case]
        def pair(key, scale=1, fmt='.0f'):
            return ' / '.join(format(float(r[key])/scale, fmt) for r in group)
        text.append(f"| {names[case]} | {pair('input_tokens')} | {pair('reused_tokens')} | {pair('prefill_chunks')} | {pair('output_tokens')} | {pair('ttft_ms',fmt='.2f')} | {pair('request_ms',1000,'.2f')} | {pair('status')} |")
    text += ['', '逐请求 CSV 另含 Context 准备、prefill、decode、RunSync、CPU sampling 时长及线性状态清零次数。失败请求保留实际已执行跨度；均值 CSV 仅计算成功请求。包含关系的时长不能相加；RunSync 是主机调用至返回的墙钟跨度，不等同于 NPU 纯执行时间。', '',
             f"缓存命中请求：{validation['cache_hit_requests']}；保留 Context 请求：{validation['same_context_requests']}；每次第二轮新增 KV 分配为 0。分配/配对释放：{memory['allocation_events']}/{memory['matched_frees']}；退出遗留 {len(memory['live_at_exit'])}，未跟踪释放 {memory['untracked_frees']}。", '',
             '两次重复输入/输出一致性：`'+json.dumps(validation['prompt_and_output_comparisons'],ensure_ascii=False)+'`。输出一致性只是本轮自洽性检查；本轮未做新的 CPU 精度对照，不能据此认定此前记录的偶发 logits 停滞问题已经修复。', '',
             '## 内存', '',
             ('**采样周期未达标：本轮不能作为均匀 250 ms 采样使用。** 下面按实际时间戳展示，时间空档没有补点。' if not composition.get('sampling_rate_within_5_percent',True) else '采样平均周期在目标的 5% 容差内；偶发时间空档仍按实测保留。'), '',
             f"采样时钟校准为 `{composition['sampler_clock_domain']}`；首次 PID 观测相对进程两种时钟的差值：`{composition['clock_alignment_start_deltas_s']}` 秒。没有直接假定 /proc/uptime 总等于 boottime。", '',
             f"目标 250 ms；图表窗口实际平均 {composition['interval_s']['mean']*1000:.3f} ms，范围 {composition['interval_s']['min']*1000:.0f}–{composition['interval_s']['max']*1000:.0f} ms。采样器跳过 {sampler['skipped_deadlines']} 个截止时间。图中 {composition['samples']} 个 DMA 点、{composition['pss_samples']} 个 PSS 点，保留实际时间，不插值。", '',
             '| DMA-BUF 成分 | 采样峰值 MiB |', '|---|---:|']
    dma_names = dict(weight_candidate_bytes='权重候选', kv_candidate_bytes='KV 候选',
                     linear_conv_candidate_bytes='Conv 状态候选', linear_recurrent_candidate_bytes='Recurrent 状态候选',
                     prefill_fm_bytes='Prefill feature map', decode_fm_bytes='Decode feature map', unattributed_bytes='未归属')
    for key,value in composition['dma_peak_bytes'].items():
        rendered = '未单独归属（不表示没有占用）' if key.startswith('linear_') and value==0 else f'{value/2**20:.4f}'
        text.append(f'| {dma_names[key]} | {rendered} |')
    text += ['', '权重、KV 与线性状态的 DMA 归类依据大小及生命周期，尚无 tensor→inode 直接关联。Feature map 是驱动命名的图级缓冲，不代表全部临时 workspace。未归属部分可能包含其他客户端。各成分峰值发生时刻可以不同，不能相加当作总峰值。DMA 图上半部保留所有成分，下半部只放大已归类的非权重成分，未归属量请看上半部。', '',
             f"未归属服务 DMA 在 {float(unknown_peak['dma_elapsed_s']):.2f} s 达到 {int(unknown_peak['unattributed_bytes'])/2**30:.3f} GiB；" +
             (f"卸载后的最后一个快照仍有 {int(after_unload[-1]['unattributed_bytes'])/2**30:.3f} GiB。" if after_unload else '没有卸载后快照。') +
             '没有客户端归属证据，不能算作 Qwen 权重、KV 或泄漏；本次也未验证设备负载隔离，耗时仅代表当时环境。', '',
             f"DMA 总采样峰值 {composition['dma_total_peak_bytes']/2**20:.3f} MiB；测试进程 PSS 峰值 {composition['pss_peak_bytes']/2**20:.3f} MiB，SwapPss 峰值 {composition['swap_pss_peak_bytes']/1024:.1f} KiB。PSS 按匿名页、文件页、共享页及统计余差划分，不使用 RSS；PSS 与 DMA 分配量不能相加。CPU embedding 的 mmap 长度也不等于其实际 PSS。", '',
             '同尺寸类别歧义：`'+json.dumps(composition.get('ambiguous_state_dma_sizes',{}),ensure_ascii=False)+'`。这些 DMA 缓冲保留在未归属部分，状态本身的准确有效载荷另由源码账本记录。', '',
             '源码账本的有效载荷峰值（与 DMA 分开计量）：', '']
    for key,value in memory['category_peak_exposed_bytes'].items():
        text.append(f'- `{key}`：{value/2**20:.4f} MiB。')
    text += ['', f"KV 候选数量落在源码读取窗口范围外的样本：{len(composition['kv_count_outside_read_window'])}；详见摘要 JSON。", '',
             '## 查看文件', '']
    for name,title in [('global-trace.json','完整 Perfetto trace'),('request-analysis.csv','逐请求性能'),
                       ('cache-decisions.csv','缓存决策'),('memory-composition-250ms.csv','逐样本内存'),
                       ('dmabuf-composition-250ms.png','DMA-BUF 堆叠柱状图'),('pss-composition-250ms.png','PSS 大小与占比图'),
                       ('state-payload-250ms.png','KV 与线性状态有效载荷图'),
                       ('validation.json','验证结果'),('capture.json','采集配置与二进制哈希')]:
        text.append('- '+link(name,title))
    text += ['', 'Trace 从进程启动覆盖模型加载、请求、卸载：主机实测线程、派生概览泳道、缓存决策、分配账本、DMA/PSS counter。概览泳道复制原跨度，不可重复累计。不包含内核调度或 NPU 内部算子时间线。详细打点和 250 ms 内存读取会影响耗时；每类仅两次，保留原始数值。', '', '## 输入文本', '']
    for name in ('short-initial.txt','short-followup.txt','short-summary.txt','short-compressed-question.txt',
                 'long-initial.txt','long-followup.txt','long-summary.txt','long-compressed-question.txt'):
        text += ['### '+name,'',(root/name).read_text(encoding='utf-8').strip(),'']
    text += ['所有实际输入另存为 `memory-<case>-<repeat>-prompt.txt`，对应真实回答和 token ID 同目录保留。']
    (root/'Qwen3.5采集报告.md').write_text('\n'.join(text)+'\n',encoding='utf-8')


if __name__=='__main__':
    report(Path(sys.argv[1]))

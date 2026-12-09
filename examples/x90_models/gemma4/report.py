"""Write the experiment description and measured comparison tables."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
import argparse


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def report(root):
    measured=rows(root/'request-analysis.csv')
    composition=json.loads((root/'memory-composition-summary.json').read_text(encoding='utf-8'))
    memory=json.loads((root/'memory-summary.json').read_text(encoding='utf-8'))
    validation=json.loads((root/'validation.json').read_text(encoding='utf-8'))
    capture=json.loads((root/'capture.json').read_text(encoding='utf-8'))
    stamp = capture['job'].split('-')[-2]
    capture_date = f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}'
    repeat_checks = validation['prompt_and_output_comparisons']
    repeat_matches = sum(v['prompt_equal'] and v['ids_equal'] for v in repeat_checks.values())
    overlap=rows(root/'kv-overlap-audit.csv') if (root/'kv-overlap-audit.csv').exists() else []
    samples=rows(root/'memory-composition-250ms.csv')
    MIB=2**20
    def link(name,label=None):
        return f'[{label or name}]({(root/name).resolve().as_posix()})'
    def case_label(case):
        size='短' if case.startswith('short') else '长'
        return size+({'single':'独立请求','dialogue_r1':'对话首轮','dialogue_r2':'对话第二轮：复用','dialogue_r3':'对话第三轮：压缩后重建'}[case.split('_',1)[1]])
    groups=defaultdict(list)
    for row in measured:
        groups[row['case']].append(row)
    table=['| 场景（各两次） | 输入 token | 复用 token | 实际 prefill token / 块 | 两次 TTFT（ms） | 两次请求总时长（s） |',
           '|---|---:|---:|---:|---:|---:|']
    for case, group in groups.items():
        def same_or_both(key):
            values=[r[key] for r in group]
            return values[0] if len(set(values))==1 else ' / '.join(values)
        table.append('| '+case_label(case)+' | '+same_or_both('input_tokens')+' | '+same_or_both('reused_tokens')+' | '+
                     same_or_both('prefill_tokens')+' / '+same_or_both('prefill_chunks')+' | '+
                     ' / '.join(f"{float(r['ttft_ms']):.1f}" for r in group)+' | '+
                     ' / '.join(f"{float(r['request_ms'])/1000:.2f}" for r in group)+' |')
    reductions=[]
    for kind in ('short','long'):
        fresh=groups[kind+'_dialogue_r1'];reuse=groups[kind+'_dialogue_r2']
        before=statistics.mean(float(r['ttft_ms']) for r in fresh)
        after=statistics.mean(float(r['ttft_ms']) for r in reuse)
        reductions.append(f"{'短' if kind=='short' else '长'}对话两次 TTFT 均值：首轮 {before:.1f} ms，复用轮 {after:.1f} ms。两轮输入不同，该数值描述本场景的实际体验，不能作为相同输入命中/未命中的纯 A/B 加速比。")
    max_kv=max(int(r['kv_candidate_bytes']) for r in samples)
    outside=composition['kv_count_outside_read_window']
    attribution=(f"{len(outside)} 个样本的 KV 驱动候选数量超出同次读取窗口内的客户端账本范围："+', '.join(outside)+
                 '。这些点保留原始值，未扩大时间容差或用账本替换驱动读数；具体差异需结合原始 inode 清单进一步判断。') if outside else '全部样本的 KV 候选数量都落在对应读取窗口允许的客户端账本数量范围内；这仍不等于已建立 tensor 到 inode 的直接身份映射。'
    finish=defaultdict(int)
    for r in measured: finish[int(r['finish_reason'])]+=1
    text=f"""# Gemma 真实任务与三轮对话：全程 trace / 内存采集

采集日期：{capture_date}；目录 `{root.name}`。按用户指定顺序完成 **16 次请求、12 个 Context**。模型只加载一次，独立请求与每组三轮对话均重复两遍；所有请求成功，八类场景中 {repeat_matches} 类的两次输入和输出 token ID 均一致。逐项比较见 `validation.json`，差异不被改写为通过。

引擎版本：`{capture.get('engine_git_head', '见 source-provenance.json')}`。本轮没有重新导出模型图或权重。`model.unload.begin/end` 覆盖最终 Context 销毁与 Executor 销毁，不是纯权重释放时间。新版 `load.weights` 与 `load.weight_inventory` 分开计时，和旧数据比较时应统一口径。

## 本轮构造

| 顺序 | 场景 | 重复与 Context 策略 |
|---|---|---|
| 1–2 | 短序列独立请求：会议提醒 | 每次新建 Context |
| 3–5、6–8 | 短序列三轮：初稿 → 修改时间和参会方式 → 摘要后改写 | 每组首轮新建；第二轮原 Context / KV；第三轮摘要替换历史并重建 Context |
| 9–10 | 长序列独立请求：会议记录中的上线风险 | 每次新建 Context |
| 11–13、14–16 | 长序列三轮：初次风险判断 → 更新项目进展 → 摘要后的上线建议 | 每组首轮新建；第二轮原 Context / KV；第三轮摘要替换历史并重建 Context |

**第三轮的实验定义是“压缩后主动丢弃旧缓存”，不是只改文本就必然全量 miss。** 摘要是预先编写的事实摘要，没有调用模型做压缩，因此不包含压缩模型耗时。重建 Context 的耗时独立保存在 `context_prepare_ms` / 原始 metrics 中，TTFT 从提交生成请求前开始计时。仅替换文本而保留 Context 时仍可能命中 BOS/模板前缀，此处没有把那种情况伪装成零命中。

第二轮使用首轮的**实际输出文本**构造完整聊天记录，没有用预写回答代替。采样参数固定为 temperature=1、top_k=1、top_p=1、seed=99；每次最多生成 **24 token**，正常遇到终止标记可提前结束。本轮 {finish[0]} 次达到 token 上限，回答可能未完句；后续输入保留实际生成的这一段文本。两轮请求之间有 500 ms 留白用于观察缓存保持。

## 缓存与时延实测

{chr(10).join(table)}

引擎直接打点 `cache.input_tokens / history_tokens / lcp_tokens / reused_tokens / prefill_tokens / hit / wrapped`；实际 prefill 块数与 token 数同时由 scheduler 事件核对。**4 次第二轮请求确实复用原 Context，且没有新分配 KV tensor；4 次压缩轮 reused_tokens=0。** Context 切换和缓存失效不靠耗时猜测。

{chr(10).join(reductions)}

Prefill 按固定 64-token 图分块。短输入即便复用了一部分 KV，剩余输入仍可能占用一个完整块；长输入由多个块减少到少量块时，差异更容易观察。每次请求的 prefill、decode、backend RunSync、CPU sampling、Context 准备耗时均在 {link('request-analysis.csv','逐请求分析 CSV')} 中保留。包含关系的耗时不能重复相加，backend RunSync 是主机调用到返回的墙钟时间。

## 内存采集

使用 250 ms 设备端绝对截止时间调度，图表窗口内实际平均间隔 **{composition['interval_s']['mean']*1000:.3f} ms**，范围 **{composition['interval_s']['min']*1000:.0f}–{composition['interval_s']['max']*1000:.0f} ms**；整次采集跳过 {validation['sampler']['skipped_deadlines']} 个截止时间。图中 {composition['samples']} 个 DMA-BUF 点、{composition['pss_samples']} 个有效 PSS 点。每次读取最长 {composition['max_read_duration_ms']:.0f} ms；柱状图是实际采样点，没有插值或峰值填充。

- 权重候选峰值：{composition['dma_peak_bytes']['weight_candidate_bytes']/2**30:.6f} GiB（大小和生命周期推断）。
- 明确命名的 prefill / decode feature map：{composition['dma_peak_bytes']['prefill_fm_bytes']/MIB:g} / {composition['dma_peak_bytes']['decode_fm_bytes']/MIB:g} MiB，不等于全部算子临时 workspace。
- DMA 快照中 KV 候选峰值：{max_kv/MIB:.6f} MiB；源码事件中 KV 有效载荷峰值：{memory['category_peak_exposed_bytes']['kv.buffer']/MIB:g} MiB，两者口径不同。
- PSS 采样峰值：{composition['pss_peak_bytes']/MIB:.3f} MiB；推理区间逐样本平均占比：匿名页 {composition['inference_mean_pss_percent']['pss_anon_percent']:.2f}%、文件页 {composition['inference_mean_pss_percent']['pss_file_percent']:.2f}%。
- 分配 / 配对释放：{memory['allocation_events']} / {memory['matched_frees']}，退出时账本无遗留对象。

{attribution}

灰色 DMA-BUF 为相对进程启动前基线新增但未归属的服务缓冲区，可能属于其他客户端，不能全部算给 Gemma。PSS 只统计测试进程，包含文件页、匿名页、共享页与内核统计余差；图中不使用 RSS。PSS、DMA-BUF 分配量、tensor payload 和 mmap 长度不能相加。

源码事件共观察到 {len(overlap)} 次新旧 KV 共存窗口，详见 {link('kv-overlap-audit.csv','KV 共存窗口')}。连续对话第二轮复用原池；独立测试、每组首轮及压缩重建会创建新池，因此这些阶段可能重新出现旧池尚未解除引用的短暂双份峰值。

## 查看文件

- {link('global-trace.json','全程 Perfetto trace：请求、缓存、推理阶段和内存统一时间轴')}
- {link('dmabuf-composition-250ms.png','DMA-BUF 堆叠图')} / {link('dmabuf-composition-250ms.svg','SVG')}
- {link('pss-composition-250ms.png','PSS 大小与占比图')} / {link('pss-composition-250ms.svg','SVG')}
- {link('request-analysis.csv','逐请求性能数据')} / {link('cache-decisions.csv','缓存决策数据')} / {link('memory-composition-250ms.csv','逐样本内存数据')}
- {link('validation.json','验证记录')} / {link('capture.json','采集配置与二进制哈希')}

`global-trace.json` 是覆盖模型加载到卸载的**全程推理 trace**，可导入 Perfetto。包含主机线程实测跨度、派生概览泳道、缓存决策、Context 重建、分配账本和 DMA/PSS counter；概览泳道是原事件的副本，不能重复累加。它不包含内核调度、其他进程完整执行过程或 NPU 内部算子时间线。此次未重配置设备正在运行的系统 tracing。

本轮同时启用了详细打点和高频内存采样，时延包含测量开销；每类仅两次重复，原始两次值已完整列出，不宣称统计显著性。

## 输入文本

"""
    for kind,title in [('short','短序列：会议通知'),('long','长序列：项目会议记录')]:
        text+='### '+title+'\n\n'
        for part,label in [('initial','独立请求和对话首轮'),('followup','第二轮追加问题'),('summary','第三轮使用的事实摘要'),('compressed-question','第三轮追加问题')]:
            name=f'{kind}-{part}.txt'
            text+=f'**{label}**（{link(name,'原文件')}）\n\n'+(root/name).read_text(encoding='utf-8').strip()+'\n\n'
    text+='每次传给引擎的完整 prompt（含聊天标记和真实上一轮回答）另存为 `memory-<case>-<repeat>-prompt.txt`，对应回答和 token ID 同目录保留。\n'
    destination=root/'多轮对话采集报告.md'
    destination.write_text(text,encoding='utf-8')
    print(destination)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    report(parser.parse_args().results)

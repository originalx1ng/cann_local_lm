"""Capture mapping-level PSS; never substitute DMA allocation sizes for PSS."""
import re
import csv
import html
import os
from pathlib import Path
from collections import Counter
from common import read_json, read_jsonl, write_json

PSS = [
    ('weights', '权重 / embedding 文件', '#3575ad'),
    ('heap', 'Runtime / 原生堆（含未细分分配）', '#e1812c'),
    ('code', 'Runtime / 代码与共享库', '#57934b'),
    ('stack', 'Runtime / 线程栈', '#a46bb0'),
    ('other', '其他 / 未归属映射', '#919191'),
]
DMA = [
    ('weights', 'NPU 权重候选（推测）', '#3575ad'),
    ('kv', 'KV 缓冲候选（推测）', '#d8ac36'),
    ('prefill', 'Runtime / Prefill feature map', '#e1812c'),
    ('decode', 'Runtime / Decode feature map', '#57934b'),
    ('other', '未归属新增服务缓冲', '#919191'),
]


def classify(mapping, weight_names):
    path = mapping['path']
    if path.removesuffix(' (deleted)').rsplit('/', 1)[-1] in weight_names:
        return 'weights'
    if 'stack' in path.lower():
        return 'stack'
    if path.startswith('[heap]') or 'native_heap' in path:
        return 'heap'
    if path.startswith('/') and ('.so' in path or path.endswith('/benchmark-text') or '/bin/' in path):
        return 'code'
    return 'other'


def write_csv(path, rows):
    if not rows:
        raise ValueError('No samples to export')
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pss_rows(root, offset, origin):
    weight_names = {Path(r['path']).name for r in read_json(root/'weights.json')['files']}
    rows, audit = [], []
    for sample in samples(root/'pss-samples.raw'):
        parts, problems, rollup_total = Counter(), [], 0
        dma_pss, dma_count = 0, 0
        for proc in sample['processes']:
            if proc['absent']:
                continue
            try:
                maps = mappings(proc['smaps'])
            except ValueError as error:
                problems.append(f"PID {proc['pid']}: {error}")
                continue
            measured = 0
            for mapping in maps:
                amount = mapping['pss_bytes']
                measured += amount
                parts[classify(mapping, weight_names)] += amount
                if 'dmabuf' in mapping['path']:
                    dma_pss += amount
                    dma_count += 1
            rollup = re.search(r'^Pss:\s+(\d+)\s+kB', proc['rollup'], re.M)
            rolled = int(rollup[1])*1024 if rollup else None
            if rolled is not None:
                rollup_total += rolled
            audit.append(dict(sample=sample['index'], pid=proc['pid'], role=proc['role'],
                read_begin_s=proc['begin'], read_end_s=proc['end'], mappings=len(maps),
                mapping_pss_bytes=measured, rollup_pss_bytes=rolled,
                rollup_minus_mapping_bytes=rolled-measured if rolled is not None else None))
        if not sample['processes']:
            problems.append('No target processes observed')
        row = dict(index=sample['index'], time_s=(sample['begin']*1e6+offset-origin)/1e6,
            read_begin_s=sample['begin'], read_end_s=sample['end'], valid=not problems,
            process_ids=','.join(str(p['pid']) for p in sample['processes']), error='; '.join(problems))
        row.update({key+'_bytes': parts[key] if not problems else None for key, _, _ in PSS})
        row.update(total_bytes=sum(parts.values()) if not problems else None,
            independent_rollup_bytes=rollup_total, dmabuf_mapping_count=dma_count,
            dmabuf_pss_bytes=dma_pss if not problems else None)
        rows.append(row)
    return rows, audit


def dma_rows(root, alloc, driver, offset, origin):
    from memory_components import module
    parse = module('analyze_driver_memory').parse_dma
    before = parse((root/'dma_before.txt').read_text(encoding='utf-8'))
    after = parse((root/'dma_after.txt').read_text(encoding='utf-8'))
    weights = {b['inode'] for b in driver['inferred_weight_candidates']}
    kv_sizes = {a['bytes']+4096 for a in alloc['allocations'] if a['category'] == 'kv.buffer'}
    # Size/lifetime candidates are explicitly uncertain: no authoritative tensor-to-inode join.
    rows, inventory = [], {}
    for path in sorted((root/'driver-samples').glob('*.json')):
        sample = read_json(path)
        text = sample.get('dma_buf', '')
        valid = driver['lifecycle_observable'] and 'Dma-buf Objects:' in text and 'exp_task_comm' in text
        parts = Counter()
        selected = {i:b for i,b in parse(text).items() if i not in before and b['exporter_task'] == 'hiaiserver'}
        for inode, buf in selected.items():
            name = buf['name']
            if inode in weights:
                kind = 'weights'
            elif name.endswith('/prefill.omc:[fm]'):
                kind = 'prefill'
            elif name.endswith('/decode.omc:[fm]'):
                kind = 'decode'
            elif name == 'NULL' and buf['bytes'] in kv_sizes and inode not in after:
                kind = 'kv'
            else:
                kind = 'other'
            parts[kind] += buf['bytes']
            inventory[inode] = dict(buf, component=kind)
        row = dict(time_s=(sample['begin']*1e6+offset-origin)/1e6,
            read_begin_s=sample['begin'], read_end_s=sample['end'], valid=valid)
        row.update({key+'_bytes': parts[key] if valid else None for key, _, _ in DMA})
        row['total_bytes'] = sum(b['bytes'] for b in selected.values()) if valid else None
        if valid:
            assert sum(parts.values()) == row['total_bytes']
        rows.append(row)
    return rows, list(inventory.values())


def plot(root, rows, components, stem, title, phases, ylim=None):
    os.environ.setdefault('MPLCONFIGDIR', str(root.parent/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(figsize=(14, 5.4), layout='constrained')
    x = [r['time_s'] for r in rows]
    widths = [x[i+1]-x[i] for i in range(len(x)-1)] + [max(.01, rows[-1]['read_end_s']-rows[-1]['read_begin_s'])]
    bottom = [0.0]*len(rows)
    for key, label, color in components:
        y = [r[key+'_bytes']/1048576 if r['valid'] else float('nan') for r in rows]
        ax.bar(x, y, width=widths, bottom=bottom, align='edge', color=color, label=label, linewidth=0, rasterized=True)
        bottom = [a+b for a,b in zip(bottom,y)]
    clusters = []
    for when, label in sorted(phases):
        if x[0] <= when <= x[-1]:
            ax.axvline(when, color='#313744', lw=.6, ls=':', alpha=.7)
            if clusters and when-clusters[-1][-1][0] < (x[-1]-x[0])*.055:
                clusters[-1].append((when,label))
            else:
                clusters.append([(when,label)])
    for cluster in clusters:
        when = sum(t for t,_ in cluster)/len(cluster)
        label = ' / '.join(dict.fromkeys(s for _,s in cluster))
        align = 'right' if when > x[0]+.8*(x[-1]-x[0]) else 'left'
        ax.text(when,1.025,label,transform=ax.get_xaxis_transform(),fontsize=8,ha=align,fontproperties=font)
    ax.set_title(title, fontproperties=font, pad=38)
    ax.set_xlabel('相对模型加载开始时间（秒）；柱宽为采样间隔', fontproperties=font)
    ax.set_ylabel('MiB')
    ax.set_xlim(x[0], x[-1]+widths[-1])
    ax.set_ylim(bottom=0)
    if ylim:
        ax.set_ylim(*ylim)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(loc='upper center', bbox_to_anchor=(.5,-.2), ncol=3, prop=font, frameon=False)
    dest = root/'figures'
    dest.mkdir(exist_ok=True)
    for suffix in ('svg','png','pdf'):
        fig.savefig(dest/(stem+'.'+suffix), dpi=170)
    plt.close(fig)


def dma_peak_composition(rows):
    """Use one observed total-peak row, never the separate component maxima."""
    valid = [(i, r) for i, r in enumerate(rows) if r['valid']]
    if not valid:
        return None
    for _, row in valid:
        amounts = [row[key+'_bytes'] for key, _, _ in DMA]
        if any(value < 0 for value in amounts) or sum(amounts) != row['total_bytes']:
            raise ValueError('DMA components do not partition the sampled total')
    index, row = min(valid, key=lambda item: (-item[1]['total_bytes'], item[1]['time_s'], item[0]))
    total = row['total_bytes']
    return dict(schema='aipc-dma-peak-composition/v1', csv_data_row=index+1,
        time_s=row['time_s'], read_begin_s=row['read_begin_s'], read_end_s=row['read_end_s'],
        total_bytes=total, tied_peak_samples=sum(r['total_bytes']==total for _, r in valid),
        selection='Earliest valid sample attaining the maximum total over the complete captured timeline.',
        scope='New hiaiserver DMA-BUF relative to this run baseline; not PSS or whole-device DMA.',
        components=[dict(key=key, label=label, color=color, bytes=row[key+'_bytes'],
            percent=100*row[key+'_bytes']/total if total else None) for key, label, color in DMA])


def export_dma_peak(root, rows=None):
    root = Path(root)
    if rows is None:
        with (root/'npu-composition.csv').open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row['valid'] = row['valid'].lower() in ('true', '1')
            for key in ('time_s', 'read_begin_s', 'read_end_s'):
                row[key] = float(row[key])
            for key in [k+'_bytes' for k, _, _ in DMA] + ['total_bytes']:
                row[key] = int(row[key]) if row['valid'] else None
    peak = dma_peak_composition(rows)
    write_json(root/'dma-peak-composition.json', peak)
    if peak is None:
        return '<section id="dma-peak"><h2>DMA 峰值成分占比</h2><p>无有效 DMA 采样，无法计算占比。</p></section>'
    write_csv(root/'dma-peak-composition.csv', peak['components'])
    plot_dma_peak(root, peak)
    return ('<section id="dma-peak"><h2>DMA 峰值成分占比</h2>'
        '<p>取整个采集窗口内新增 DMA 总量最高的同一个采样点；各成分占比的分母均为该时刻总量。'
        '若多个采样并列最高，取最早一个；不使用各成分各自的峰值拼图。</p>'
        '<img src="figures/dma-peak-composition.svg" alt="DMA 总量峰值时各成分的百分比饼图">'
        '<p>数据：<a href="dma-peak-composition.csv">成分与百分比 CSV</a> · '
        '<a href="dma-peak-composition.json">峰值采样详情</a>；导出：'
        '<a href="figures/dma-peak-composition.svg">SVG</a> · '
        '<a href="figures/dma-peak-composition.png">PNG</a> · '
        '<a href="figures/dma-peak-composition.pdf">PDF</a>。</p></section>')


def plot_dma_peak(root, peak):
    os.environ.setdefault('MPLCONFIGDIR', str(root.parent/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    font = FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
    fig = plt.figure(figsize=(14, 5.5), facecolor='white')
    fig.text(.04, .93, 'DMA 峰值时的成分占比', fontproperties=font, fontsize=20, color='#25354b')
    fig.text(.04, .865, f"峰值 {peak['total_bytes']/1048576:,.2f} MiB  ·  相对模型加载开始 {peak['time_s']:.3f} s"
        f"  ·  并列峰值 {peak['tied_peak_samples']} 个采样，取最早一个",
        fontproperties=font, fontsize=11, color='#526074')
    ax = fig.add_axes([.035, .15, .38, .64])
    nonzero = [c for c in peak['components'] if c['bytes'] > 0]
    if nonzero:
        ax.pie([c['bytes'] for c in nonzero], colors=[c['color'] for c in nonzero],
            startangle=90, counterclock=False, autopct=lambda p: f'{p:.2f}%' if p >= 5 else '',
            pctdistance=.57, textprops={'color':'white', 'fontsize':17, 'weight':'bold'},
            wedgeprops={'linewidth':.5, 'edgecolor':'white'})
    else:
        ax.text(.5, .5, '峰值为 0，百分比未定义', ha='center', va='center',
                transform=ax.transAxes, fontproperties=font)
    ax.set_aspect('equal')
    ax.axis('off')
    table = fig.add_axes([.445, .18, .52, .59])
    table.set_xlim(0, 1); table.set_ylim(0, 1); table.axis('off')
    for x, label, align in [(0, '成分', 'left'), (.80, 'MiB', 'right'), (1, '占峰值总量', 'right')]:
        table.text(x, .96, label, ha=align, fontproperties=font, fontsize=11, color='#526074')
    table.axhline(.91, color='#d5dce7', linewidth=1)
    for i, component in enumerate(peak['components']):
        y = .81 - i*.14
        table.add_patch(Rectangle((0, y-.018), .023, .038, color=component['color']))
        table.text(.04, y, component['label'], va='center', fontproperties=font, fontsize=11)
        table.text(.80, y, f"{component['bytes']/1048576:,.2f}", ha='right', va='center', fontsize=12)
        value = '—' if component['percent'] is None else f"{component['percent']:.2f}%"
        table.text(1, y, value, ha='right', va='center', fontsize=12, weight='bold')
    fig.text(.04, .085, '与堆叠图使用相同颜色；未归属项保留。权重 / KV 为候选归属，分配量不等于 PSS。',
             fontproperties=font, fontsize=10, color='#526074')
    fig.text(.04, .035, f"来源：npu-composition.csv 第 {peak['csv_data_row']} 条数据；"
             f"读取窗口 {peak['read_end_s']-peak['read_begin_s']:.3f} s。占比四舍五入后合计可能略偏离 100%。",
             fontproperties=font, fontsize=9, color='#526074')
    dest = root/'figures'
    dest.mkdir(exist_ok=True)
    for suffix in ('svg', 'png', 'pdf'):
        fig.savefig(dest/('dma-peak-composition.'+suffix), dpi=170)
    plt.close(fig)


def export(root, memory):
    from memory_components import clock_alignment, csv_rows
    root = Path(root)
    driver_samples = csv_rows(root/'driver-memory.csv')
    for row in driver_samples:
        for key in ('uptime_s','read_end_s'):
            row[key] = float(row[key])
    alignment = clock_alignment(read_json(root/'runtime.json'), driver_samples)
    records = read_jsonl(root/'records.jsonl')
    life = read_json(root/'lifecycle.json') if (root/'lifecycle.json').exists() else {}
    origin = life.get('model_load_begin_us', read_json(root/'runtime.json')['monotonic_us'])
    phases = []
    for key,label in [('model_load_begin_us','加载'),('warmup_begin_us','预热'),('warmup_end_us','预热结束'),('model_unload_begin_us','卸载')]:
        if key in life:
            phases.append(((life[key]-origin)/1e6,label))
    for record in records:
        phases += [((record['start_us']-origin)/1e6,'正式请求'),((record['end_us']-origin)/1e6,'请求结束')]
    events = csv_rows(root/'engine-events.csv')
    for phase,label in [('prefill','Prefill'),('decode','Decode')]:
        stamps = [int(e['start_us']) for e in events if e['name']=='scheduler.step' and e['phase']==phase
                  and any(str(r.get('context_id'))==e['context'] for r in records)]
        if stamps:
            phases.append(((min(stamps)-origin)/1e6,label))
    offset = alignment['offset_to_monotonic_us']
    pss, audit = pss_rows(root, offset, origin)
    dma, inventory = dma_rows(root, memory['ledger'], memory['driver'], offset, origin)
    write_csv(root/'pss-composition.csv', pss)
    write_csv(root/'pss-rollup-audit.csv', audit)
    write_csv(root/'npu-composition.csv', dma)
    write_json(root/'npu-buffer-attribution.json', inventory)
    summary = dict(schema='aipc-additive-memory/v1', clock_alignment=alignment,
        pss_scope='runner + hiaiserver processes; measured per-VMA Pss, including shared service background',
        pss_samples=len(pss), pss_invalid_samples=sum(not r['valid'] for r in pss),
        pss_peak_bytes=max((r['total_bytes'] for r in pss if r['valid']), default=None),
        dmabuf_mapping_pss_peak_bytes=max((r['dmabuf_pss_bytes'] for r in pss if r['valid']), default=None),
        dma_scope='New hiaiserver DMA-BUF inodes relative to pre-run snapshot; deduplicated; not PSS',
        dma_peak_bytes=max((r['total_bytes'] for r in dma if r['valid']), default=None),
        dma_invalid_samples=sum(not r['valid'] for r in dma),
        max_pss_read_window_s=max(r['read_end_s']-r['read_begin_s'] for r in pss),
        note='Within each chart components partition its total. Never add the two charts. KV/weight DMA labels are inferred; unknown stays unknown.')
    for rows, parts in [(pss,PSS),(dma,DMA)]:
        assert all(sum(r[k+'_bytes'] for k,_,_ in parts)==r['total_bytes'] for r in rows if r['valid'])
    write_json(root/'memory-composition-summary.json', summary)
    plot(root,pss,PSS,'pss-composition','真实 PSS 成分 · 宿主推理进程 + HiAI 服务',phases)
    plot(root,dma,DMA,'npu-composition','NPU DMA-BUF 成分 · 本轮新增服务分配量（非 PSS）',phases)
    # A second scale shows the smaller allocations without cutting or hiding the full total.
    nonweights = [dict(r, weights_bytes=0, total_bytes=(r['total_bytes']-r['weights_bytes']) if r['valid'] else None) for r in dma]
    plot(root,nonweights,DMA[1:],'npu-runtime-composition','NPU 细节 · KV 候选与运行时（权重另见完整图）',phases)
    page = '''<!doctype html><meta charset="utf-8"><title>推理过程内存成分</title>
<style>body{font:16px system-ui;margin:32px auto;max-width:1300px;line-height:1.65}img{width:100%}a{color:#245fa3}.note{background:#f1f5fa;padding:18px}table{border-collapse:collapse}td,th{border:1px solid #ccd;padding:8px}</style>'''
    page += '<h1>'+html.escape(root.name)+'</h1><p><a href="timing-breakdown.html">端到端分阶段耗时表</a> · <a href="report.html">请求指标</a> · <a href="trace-memory.json">原始 trace</a> · <a href="../index.html">8 条用例目录</a></p>'
    page += '<div class="note">每个时刻的各色成分可相加，得到同一张图的总量；两张图不可相加。密集堆叠柱沿时间轴连续排列。空白为无有效观测，不补为 0。外部采样目标 1 秒，实际读取耗时与时间戳保留；本轮耗时包含诊断开销。</div>'
    page += '<h2>真实 PSS</h2><p>逐映射读取 Pss 字段，并按互斥规则归类。同一时刻图顶等于这些映射的 PSS 合计；独立读取的 smaps_rollup 仅作审计。范围包含 runner 和 HiAI 服务的 PSS 份额，服务还可能承载其他客户端。未标注用途的匿名分配保留在堆 / 未归属项。</p>'
    page += '<p>此设备的 NPU DMA-BUF 映射在本次有效采样中最大 PSS 合计为 '+str(summary['dmabuf_mapping_pss_peak_bytes'])+' bytes。这不代表 NPU 没有使用内存；此接口不能给出 NPU 权重、KV 的 PSS 分摊。'+str(summary['pss_invalid_samples'])+' 个无效采样保留为空白。</p><img src="figures/pss-composition.svg" alt="PSS 随时间的堆叠成分图">'
    page += '<p>这里严格采用 smaps 的 Pss 口径。HarmonyOS hidumper 的 Total 还可能包含单列 Graph / DMA；不能将其直接与本图视为同一总量。</p>'
    if (root/'live-hidumper-memory.txt').exists():
        page += '<p><a href="live-hidumper-memory.txt">本条运行中的 hidumper 交叉核对快照</a>（额外观测；不是连续采样）。</p>'
    page += '<h2>NPU 分配量（独立口径）</h2><p>仅统计相对本轮开始新增的 hiaiserver DMA-BUF，每个 inode 在一个采样中只计一次。权重候选依赖大小、生命周期与编译文件总量的对应；KV 候选依赖 GetSize + 4096 的大小与释放周期匹配。二者均不是驱动提供的权威用途标签。[fm] 采用驱动命名；其余保留为未归属，不强行拆成 workspace。</p><img src="figures/npu-composition.svg" alt="NPU 分配量堆叠图"><img src="figures/npu-runtime-composition.svg" alt="NPU 运行时和 KV 候选细节">'
    page += '<p><a href="pss-composition.csv">PSS 时序 CSV</a> · <a href="pss-rollup-audit.csv">PSS 审计</a> · <a href="npu-composition.csv">NPU 时序 CSV</a> · <a href="npu-buffer-attribution.json">逐缓冲归属</a> · <a href="memory-composition-summary.json">口径与校验</a> · <a href="memory-components.json">完整分配台账</a></p>'
    peak_html = export_dma_peak(root, dma)
    anchor = '<img src="figures/npu-runtime-composition.svg" alt="NPU 运行时和 KV 候选细节">'
    page = page.replace(anchor, anchor + peak_html)
    page += '<p>导出：<a href="figures/pss-composition.pdf">PSS PDF</a> · <a href="figures/npu-composition.pdf">NPU PDF</a> · <a href="figures/npu-runtime-composition.pdf">运行时细节 PDF</a>；同目录含 PNG、SVG。</p><p>PSS 定义参考 <a href="https://docs.kernel.org/filesystems/proc.html">Linux proc 文档</a>；设备可见性限制以保留的原始 smaps 为准。</p>'
    (root/'memory-components.html').write_text(page,encoding='utf-8')
    return summary


def samples(path):
    sample = process = section = None
    with open(path, encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('@@SAMPLE\t'):
                if sample is not None:
                    raise ValueError('Incomplete PSS sample')
                _, index, stamp, pid = line.split()
                sample = dict(index=int(index), begin=float(stamp), runner_pid=int(pid), processes=[])
            elif line.startswith('@@PROCESS\t'):
                _, pid, role, stamp = line.split()
                process = dict(pid=int(pid), role=role, begin=float(stamp), smaps=[], rollup=[], absent=False)
                section = None
            elif line.strip() == '@@SMAPS':
                section = 'smaps'
            elif line.strip() == '@@ROLLUP':
                section = 'rollup'
            elif line.strip() == '@@ABSENT':
                process['absent'] = True
            elif line.startswith('@@PROCESS_END\t'):
                process['end'] = float(line.split()[1])
                for key in ('smaps', 'rollup'):
                    process[key] = ''.join(process[key])
                sample['processes'].append(process)
                process, section = None, None
            elif line.startswith('@@END\t'):
                sample['end'] = float(line.split()[1])
                yield sample
                sample = None
            elif section and process is not None:
                process[section].append(line)
            elif line.strip():
                raise ValueError('Unexpected PSS stream framing: '+line[:100])
    if sample is not None:
        raise ValueError('Truncated PSS stream')


MAPPING = re.compile(r'^([0-9a-fA-F]+)-([0-9a-fA-F]+)\s+(\S+)\s+([0-9a-fA-F]+)\s+(\S+)\s+(\d+)\s*(.*)$')


def mappings(text):
    result, current = [], None
    for line in text.splitlines():
        match = MAPPING.match(line)
        if match:
            if current is not None:
                if 'pss_bytes' not in current:
                    raise ValueError('Mapping has no Pss field')
                result.append(current)
            a, b, perms, offset, device, inode, path = match.groups()
            current = dict(start=int(a, 16), end=int(b, 16), permissions=perms, offset=int(offset,16),
                           device=device, inode=int(inode), path=path.strip())
        elif current is not None:
            value = re.match(r'^(Pss|Rss|Size):\s+(\d+)\s+kB$', line.strip())
            if value:
                current[value[1].lower()+'_bytes'] = int(value[2])*1024
    if current is not None:
        if 'pss_bytes' not in current:
            raise ValueError('Last mapping has no Pss field')
        result.append(current)
    if not result:
        raise ValueError('No readable smaps mappings')
    return result


def augment_sampler(source):
    start = 'exec 3>driver-samples.raw'
    end = "        printf '@@END\\t%s\\n' \"$end\""
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError('Unexpected driver sampler format')
    source = source.replace(start, start+'\nexec 4>pss-samples.raw')
    extra = r'''
        {
            read pss_begin rest </proc/uptime
            printf '@@SAMPLE\t%d\t%s\t%d\n' "$count" "$pss_begin" "$pid"
            pss_services=$(pidof hiaiserver 2>/dev/null)
            for pss_pid in "$pid" $pss_services; do
                [ "$pss_pid" -gt 0 ] || continue
                pss_role=service
                [ "$pss_pid" = "$pid" ] && pss_role=runner
                read pss_process_begin rest </proc/uptime
                printf '@@PROCESS\t%d\t%s\t%s\n' "$pss_pid" "$pss_role" "$pss_process_begin"
                if [ -d "/proc/$pss_pid" ]; then
                    printf '@@SMAPS\n'
                    cat "/proc/$pss_pid/smaps" 2>&1
                    printf '@@ROLLUP\n'
                    cat "/proc/$pss_pid/smaps_rollup" 2>&1
                else
                    printf '@@ABSENT\n'
                fi
                read pss_process_end rest </proc/uptime
                printf '@@PROCESS_END\t%s\n' "$pss_process_end"
            done
            read pss_end rest </proc/uptime
            printf '@@END\t%s\n' "$pss_end"
        } >&4
        read end rest </proc/uptime
'''
    return source.replace(end, extra+end)

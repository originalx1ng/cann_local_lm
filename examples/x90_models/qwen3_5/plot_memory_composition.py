"""Audit periodic snapshots and draw DMA-BUF / process-PSS stacked bars."""
import argparse
import bisect
import csv
import json
import os
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profiling"))
from analyze_driver_memory import parse_dma

MIB = 2**20
GIB = 2**30
DMA_COMPONENTS = [
    ('weight_candidate_bytes', '权重（推断）', '#3974bd'),
    ('kv_candidate_bytes', 'KV cache（大小与生命周期匹配）', '#ef9b32'),
    ('linear_conv_candidate_bytes', 'Conv 状态（推断）', '#c85c72'),
    ('linear_recurrent_candidate_bytes', 'Recurrent 状态（仅可区分时）', '#8a6c42'),
    ('prefill_fm_bytes', 'Prefill feature map', '#2b9e87'),
    ('decode_fm_bytes', 'Decode feature map', '#9467bd'),
    ('unattributed_bytes', '未归属（I/O、其他服务缓冲区等）', '#adb5bd'),
]
PSS_COMPONENTS = [
    ('pss_anon_bytes', '匿名页 PSS', '#ef9b32'),
    ('pss_file_bytes', '文件页 PSS', '#3974bd'),
    ('pss_shmem_bytes', '共享内存页 PSS', '#2b9e87'),
    ('pss_residual_bytes', '内核统计余差', '#adb5bd'),
]


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, allow_irregular_sampling=False, allow_failed_requests=False, allow_slow_sampling=False):
    capture = json.loads((root / 'capture.json').read_text(encoding='utf-8'))
    target_interval = float(capture.get('interval_s', 1))
    interval_label = '1s' if target_interval == 1 else f'{round(target_interval*1000)}ms'
    clocks = csv_rows(root / 'memory-clock.csv')
    offset_us = statistics.median(int(r['boottime_us']) - int(r['monotonic_us']) for r in clocks)
    offset_spread = max(int(r['boottime_us']) - int(r['monotonic_us']) for r in clocks) - min(
        int(r['boottime_us']) - int(r['monotonic_us']) for r in clocks)
    if offset_spread > 20_000:
        raise ValueError('Boot/monotonic clock offset changed; cannot align this run with one offset')
    boot_offset_us = offset_us
    first_pid_sample = None
    for path in sorted((root/'driver-samples').glob('*.json')):
        raw = json.loads(path.read_text(encoding='utf-8'))
        if int(raw['pid']) == int(capture['pid']):
            first_pid_sample = float(raw['begin'])
            break
    if first_pid_sample is None:
        raise ValueError('No sampler observation of target PID')
    # Match the startup pid marker against both measured clocks. On this ROM,
    # HDC /proc/uptime aligns with the process monotonic clock after suspend.
    candidates = {key:first_pid_sample-int(clocks[0][key])/1e6 for key in ('boottime_us','monotonic_us')}
    clock_domain = min(candidates, key=lambda key: abs(candidates[key]))
    if not -.02 <= candidates[clock_domain] <= max(1.0, 3*target_interval):
        raise ValueError(f'Unresolved sampler clock alignment: {candidates}')
    if clock_domain == 'monotonic_us': offset_us = 0
    origin = (int(clocks[0]['monotonic_us']) + offset_us) / 1e6
    unload = next((int(r['monotonic_us']) + offset_us) / 1e6 for r in clocks if r['event'] == 'model.unload.end')
    samples = []
    pre_process_baseline = None
    for f in sorted((root / 'driver-samples').glob('*.json')):
        raw = json.loads(f.read_text(encoding='utf-8'))
        begin, end = float(raw['begin']), float(raw['end'])
        if end < origin and 'Dma-buf Objects:' in raw['dma_buf']:
            pre_process_baseline = (f.name, raw)
        if origin - 1 <= begin <= unload + 5:
            if 'Dma-buf Objects:' not in raw['dma_buf']:
                raise ValueError('Missing DMA-BUF snapshot: ' + f.name)
            samples.append((f.name, raw, parse_dma(raw['dma_buf'])))
    if len(samples) < 5:
        raise ValueError('Not enough samples')
    intervals = [float(b[1]['begin']) - float(a[1]['begin']) for a, b in zip(samples, samples[1:])]
    tolerance = max(.15, .2 * target_interval)
    irregular_intervals = [i for i, value in enumerate(intervals)
                           if value < target_interval-tolerance or value > target_interval+tolerance]
    if irregular_intervals and not allow_irregular_sampling:
        raise ValueError(f'Not a valid {interval_label} capture: interval range {min(intervals):.3f}..{max(intervals):.3f}')
    sampling_rate_valid = abs(statistics.mean(intervals)-target_interval) <= target_interval*.05
    if not sampling_rate_valid and not allow_slow_sampling:
        raise ValueError('Actual average interval differs from the requested period by more than 5%')
    # The terminal can wait for unlock before launching Qwen3.5. Use the last
    # complete snapshot before process start, excluding unrelated intervening work.
    if pre_process_baseline is None:
        raise ValueError('No complete DMA baseline before process start')
    before = parse_dma(pre_process_baseline[1]['dma_buf'])
    after = parse_dma((root / 'dma_after.txt').read_text(encoding='utf-8'))
    events = csv_rows(root / 'memory-memory.csv')
    if any('dropped' in r['category'] and int(r['bytes']) != 0 for r in events):
        raise ValueError('Allocation trace dropped events')
    allocations = [r for r in events if r['action'] in ('alloc', 'free')]
    # A driver list is read over a finite interval. /proc/uptime truncates to
    # centiseconds, so its end timestamp also carries up to 10 ms uncertainty.
    kv_objects = set()
    kv_change_times, kv_change_counts = [float('-inf')], [0]
    for event in allocations:
        changed = False
        if event['action'] == 'alloc' and event['category'] == 'kv.buffer':
            kv_objects.add(event['object'])
            changed = True
        elif event['action'] == 'free' and event['object'] in kv_objects:
            kv_objects.remove(event['object'])
            changed = True
        if changed:
            kv_change_times.append((int(event['time_us']) + offset_us) / 1e6)
            kv_change_counts.append(len(kv_objects))
    kv_sizes = {int(r['bytes']) for r in allocations if r['action'] == 'alloc' and r['category'] == 'kv.buffer'}
    # This device's observed KV DMA allocation sizes include one extra 4 KiB page.
    # This is a matching heuristic, not a general NNRT allocator contract.
    kv_dma_sizes = {size + 4096 for size in kv_sizes}
    state_dma_sizes = {}
    for category, column in [('linear.conv.buffer', 'linear_conv_candidate_bytes'),
                             ('linear.recurrent.buffer', 'linear_recurrent_candidate_bytes')]:
        for size in {int(r['bytes']) for r in allocations if r['action']=='alloc' and r['category']==category}:
            extent = ((size + 4095) // 4096) * 4096 + 4096
            # Ambiguous sizes remain unattributed instead of claiming identity.
            if extent in kv_dma_sizes or extent in state_dma_sizes:
                state_dma_sizes[extent] = None
            else:
                state_dma_sizes[extent] = column
    extent_categories = {}
    for event in allocations:
        if event['action']=='alloc' and event['category'] in ('kv.buffer','tensor.buffer','linear.conv.buffer','linear.recurrent.buffer'):
            size = int(event['bytes'])
            extent = ((size + 4095) // 4096) * 4096 + 4096
            extent_categories.setdefault(extent, set()).add(event['category'])
    ambiguous_state_sizes = {size: sorted(extent_categories.get(size, set())) for size in state_dma_sizes
                             if len(extent_categories.get(size, set()))>1}
    for size in ambiguous_state_sizes:
        state_dma_sizes[size] = None
    seen = {}
    for name, raw, dma in samples:
        for inode, b in dma.items():
            if inode in before or b['exporter_task'] != 'hiaiserver':
                continue
            if inode in seen:
                assert seen[inode]['bytes'] == b['bytes'], 'inode reused with a different size'
                seen[inode]['last_sample'] = name
            else:
                seen[inode] = dict(b, first_sample=name, last_sample=name, remains_after=inode in after)
    for extent, column in list(state_dma_sizes.items()):
        if not column: continue
        category = 'linear.conv.buffer' if column=='linear_conv_candidate_bytes' else 'linear.recurrent.buffer'
        live_state, peak_count = set(), 0
        for event in allocations:
            if event['action']=='alloc' and event['category']==category and ((int(event['bytes'])+4095)//4096)*4096+4096==extent:
                live_state.add(event['object'])
                peak_count = max(peak_count, len(live_state))
            elif event['action']=='free': live_state.discard(event['object'])
        observed_peak = max(sum(i in seen and b['name']=='NULL' and b['bytes']==extent for i,b in dma.items()) for _,_,dma in samples)
        if observed_peak>peak_count:
            state_dma_sizes[extent] = None
            ambiguous_state_sizes[extent] = [category, f'extra same-size DMA buffers: peak {observed_peak} versus ledger {peak_count}']
    for b in seen.values():
        if b['name'] in ('e2e/prefill/prefill.omc:[fm]', 'e2e/decode/decode.omc:[fm]'):
            category = 'prefill_fm_bytes' if '/prefill/' in b['name'] else 'decode_fm_bytes'
            evidence = 'explicit driver buffer name'
        elif b['name'] == 'NULL' and b['bytes'] > 200_000_000 and not b['remains_after']:
            category, evidence = 'weight_candidate_bytes', 'inferred from size and load/unload lifetime; no tensor-to-inode join'
        elif b['name'] == 'NULL' and b['bytes'] in kv_dma_sizes and not b['remains_after']:
            category, evidence = 'kv_candidate_bytes', 'payload + 4096 B size match and lifetime; no tensor-to-inode join'
        elif b['name'] == 'NULL' and state_dma_sizes.get(b['bytes']) and not b['remains_after']:
            category, evidence = state_dma_sizes[b['bytes']], 'page-rounded payload + 4096 B size match and lifetime; no tensor-to-inode join'
        else:
            category, evidence = 'unattributed_bytes', 'new service buffer; ownership/type not proven'
        b.update(category=category, evidence=evidence)
    rows = []
    live = {}
    cursor = 0
    for name, raw, dma in samples:
        begin, end = float(raw['begin']), float(raw['end'])
        dma_time = (float(raw['dma_begin']) + end) / 2
        while cursor < len(allocations) and (int(allocations[cursor]['time_us']) + offset_us) / 1e6 <= dma_time:
            event = allocations[cursor]
            if event['action'] == 'alloc':
                if event['object'] in live:
                    raise ValueError('Overlapping object IDs in allocation ledger')
                live[event['object']] = event
            else:
                if event['object'] not in live:
                    raise ValueError('Unmatched free in allocation ledger')
                del live[event['object']]
            cursor += 1
        row = dict(sample=name, elapsed_s=begin-origin, dma_elapsed_s=dma_time-origin,
                   device_uptime_s=begin, read_duration_ms=(end-begin)*1000,
                   pss_read_window_ms=(float(raw['dma_begin'])-begin)*1000)
        row.update({key: 0 for key, _, _ in DMA_COMPONENTS})
        kv_count = 0
        for inode, b in dma.items():
            if inode in seen:
                row[seen[inode]['category']] += b['bytes']
                kv_count += seen[inode]['category'] == 'kv_candidate_bytes'
        row['new_hiaiserver_dma_bytes'] = sum(row[key] for key, _, _ in DMA_COMPONENTS)
        row['global_dma_bytes'] = sum(b['bytes'] for b in dma.values())
        kv_live = [e for e in live.values() if e['category'] == 'kv.buffer']
        row.update(kv_dma_count=kv_count, ledger_kv_count=len(kv_live),
                   ledger_kv_payload_bytes=sum(int(e['bytes']) for e in kv_live))
        for cat, key in [('linear.conv.buffer','ledger_linear_conv_payload_bytes'),('linear.recurrent.buffer','ledger_linear_recurrent_payload_bytes')]:
            row[key] = sum(int(e['bytes']) for e in live.values() if e['category']==cat)
        left = bisect.bisect_right(kv_change_times, float(raw['dma_begin'])) - 1
        right = bisect.bisect_right(kv_change_times, end + .01)
        read_window_counts = kv_change_counts[left:right]
        row['ledger_kv_count_min_during_dma_read'] = min(read_window_counts)
        row['ledger_kv_count_max_during_dma_read'] = max(read_window_counts)
        row['kv_count_within_read_window_range'] = int(min(read_window_counts) <= kv_count <= max(read_window_counts))
        pss = {key: int(value)*1024 for key, value in re.findall(r'^(Pss\w*|SwapPss):\s+(\d+) kB',
                                                               raw.get('smaps_rollup', ''), re.M)}
        valid = all(k in pss for k in ('Pss', 'Pss_Anon', 'Pss_File', 'Pss_Shmem'))
        row['pss_valid'] = int(valid)
        row['pss_total_bytes'] = pss.get('Pss', '')
        for key, metric in [('pss_anon_bytes', 'Pss_Anon'), ('pss_file_bytes', 'Pss_File'),
                            ('pss_shmem_bytes', 'Pss_Shmem')]:
            row[key] = pss.get(metric, '')
        residual = pss['Pss'] - sum(pss[k] for k in ('Pss_Anon', 'Pss_File', 'Pss_Shmem')) if valid else ''
        if valid and residual < 0:
            raise ValueError('Negative PSS residual; inspect kernel accounting before plotting')
        row['pss_residual_bytes'] = residual
        row['swap_pss_bytes'] = pss.get('SwapPss', '')
        # Pss_HHP is retained for audit, never added again to the disjoint page types.
        row['pss_hhp_bytes_not_additive'] = pss.get('Pss_HHP', '')
        for key, _, _ in PSS_COMPONENTS:
            row[key.replace('_bytes', '_percent')] = 100*row[key]/pss['Pss'] if valid and pss['Pss'] else ''
        rows.append(row)
    write_csv(root / f'memory-composition-{interval_label}.csv', rows)
    write_csv(root / 'dmabuf-attribution.csv', sorted(seen.values(), key=lambda b: b['inode']))
    valid_pss = [r for r in rows if r['pss_valid']]
    metrics = csv_rows(root / 'memory-metrics.csv')
    expected_requests = int(capture.get('expected_requests', 6))
    max_output_tokens = int(capture.get('max_output_tokens', 8))
    if not allow_failed_requests:
        assert len(metrics) == expected_requests and all(int(r['status']) == 0 for r in metrics)
    assert 0 < len(metrics) <= expected_requests and all(0 <= int(r['total_tokens']) <= max_output_tokens for r in metrics)
    def phase_label(r):
        short = r['case'].startswith('short')
        label = ('短' if short else '长') + ('失败·' if int(r['status']) else '')
        if '_single' in r['case']:
            return label + '独' + str(int(r['repeat'])+1)
        if '_dialogue_r' in r['case']:
            return label + '会' + str(int(r['repeat'])+1) + '-' + r['case'][-1]
        return label + str(int(r['repeat'])+1)
    phases = [(int(r['start_us'])/1e6+offset_us/1e6-origin,
               int(r['end_us'])/1e6+offset_us/1e6-origin,
               phase_label(r)) for r in metrics]
    inference_pss = [r for r in valid_pss if phases[0][0] <= r['elapsed_s'] <= phases[-1][1]]
    summary = dict(sampling_rate_within_5_percent=sampling_rate_valid, slow_sampling_explicitly_allowed=allow_slow_sampling, sampler_clock_domain=clock_domain, clock_alignment_start_deltas_s=candidates, measured_boot_minus_monotonic_us=boot_offset_us, failed_requests=sum(int(r["status"]) != 0 for r in metrics), expected_requests=expected_requests, ambiguous_state_dma_sizes=ambiguous_state_sizes, samples=len(rows), pss_samples=len(valid_pss),
        target_interval_s=target_interval, interval_label=interval_label,
        irregular_interval_count=len(irregular_intervals),
        irregular_interval_samples=[samples[i+1][0] for i in irregular_intervals],
        irregular_sampling_explicitly_allowed=allow_irregular_sampling,
        dma_baseline_sample=pre_process_baseline[0], interval_s=dict(
        min=min(intervals), mean=statistics.mean(intervals), max=max(intervals)),
        max_read_duration_ms=max(r['read_duration_ms'] for r in rows),
        clock_offset_us=offset_us, clock_offset_spread_us=offset_spread,
        dma_peak_bytes={key: max(r[key] for r in rows) for key, _, _ in DMA_COMPONENTS},
        dma_total_peak_bytes=max(r['new_hiaiserver_dma_bytes'] for r in rows),
        kv_count_mismatches=[r['sample'] for r in rows if r['kv_dma_count'] != r['ledger_kv_count']],
        kv_count_outside_read_window=[r['sample'] for r in rows if not r['kv_count_within_read_window_range']],
        pss_peak_bytes=max(r['pss_total_bytes'] for r in valid_pss),
        pss_components_peak_bytes={key:max(r[key] for r in valid_pss) for key, _, _ in PSS_COMPONENTS},
        pss_file_percent_range=[min(r['pss_file_percent'] for r in valid_pss),max(r['pss_file_percent'] for r in valid_pss)],
        pss_anon_percent_range=[min(r['pss_anon_percent'] for r in valid_pss),max(r['pss_anon_percent'] for r in valid_pss)],
        swap_pss_peak_bytes=max(r['swap_pss_bytes'] for r in valid_pss), requests=len(metrics),
        inference_mean_pss_bytes={key:statistics.mean(r[key] for r in inference_pss)
                                  for key in ['pss_total_bytes'] + [c[0] for c in PSS_COMPONENTS]},
        inference_mean_pss_percent={key.replace('_bytes', '_percent'):statistics.mean(
            r[key.replace('_bytes', '_percent')] for r in inference_pss) for key, _, _ in PSS_COMPONENTS},
        limitations=[
            'DMA chart scope: hiaiserver inodes absent in the last complete snapshot before process start; unrelated/new service allocations stay unattributed.',
            'Weights, KV and linear states are inferred classifications, not a per-tensor-to-inode identity mapping.',
            'Feature-map allocations do not establish all operator workspace peaks.',
            f'Bars are real point-in-time samples on {interval_label} deadlines, not interval averages or peak envelopes.',
            'DMA reads are not atomic. Plot timestamps use read-window midpoints; uptime endpoints have 10 ms granularity.',
            'PSS is for the benchmark process only; neither hiaiserver CPU PSS nor system-wide file cache is included.',
            'Missing PSS before startup/after exit is omitted, not filled with zero; no RSS is plotted.',
            'Pss_HHP is not added to Pss_Anon/Pss_File/Pss_Shmem. DMA-BUF sizes and PSS are not additive.',
        ])
    (root / 'memory-composition-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return rows, summary, phases


def plot(root, rows, summary, phases):
    target_interval = summary['target_interval_s']
    interval_label = summary['interval_label']
    interval_text = f'{target_interval*1000:g} ms'
    timing_warning = ''
    if summary.get('irregular_interval_count'):
        timing_warning = (f"采样质量：目标 {interval_text}，实测平均 {summary['interval_s']['mean']*1000:.2f} ms，"
                          f"范围 {summary['interval_s']['min']*1000:.0f}–{summary['interval_s']['max']*1000:.0f} ms；"
                          f"{summary['irregular_interval_count']} 处间隔超出容差。保留真实时间空档，未插值。")
    run_note = f" · {summary['requests']}/{summary['expected_requests']} 请求，失败 {summary['failed_requests']}"
    if not summary.get('sampling_rate_within_5_percent', True):
        run_note += f" · 采样未达标（均值 {summary['interval_s']['mean']*1000:.0f} ms）"
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gemma-trace-mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False,
                         'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'svg.fonttype': 'path', 'figure.facecolor': '#ffffff', 'axes.axisbelow': True})
    xlim = (min(r['elapsed_s'] for r in rows)-.7, max(r['elapsed_s'] for r in rows)+.7)

    def decorate(ax):
        ax.set_xlim(xlim)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.18)
        for start, end, label in phases:
            ax.axvline(start, color='#334155', linewidth=.6, alpha=.4, linestyle='--')
            ax.text((start+end)/2, 1.015, label, transform=ax.get_xaxis_transform(),
                    ha='center', va='bottom', fontsize=9, color='#475569')
        ax.set_xlabel(f'距测试进程启动的时间（秒）· 目标周期 {interval_text} · 每根柱为一次实测快照')

    def bars(ax, data, components, scale, percent=False, time_key='elapsed_s'):
        bottom = np.zeros(len(data))
        x = np.array([r[time_key] for r in data])
        for key, label, color in components:
            values = np.array([r[key] for r in data], dtype=float)
            if percent:
                values = values / np.array([r['pss_total_bytes'] for r in data]) * 100
            else:
                values = values / scale
            ax.bar(x, values, bottom=bottom, width=.84*target_interval, color=color, label=label, linewidth=0)
            bottom += values
        decorate(ax)

    figure_width = 18 if len(phases) > 6 else 14
    fig, axes = plt.subplots(2, 1, figsize=(figure_width, 8), sharex=True)
    fig.subplots_adjust(top=.78, bottom=.13, hspace=.36, left=.075, right=.98)
    fig.suptitle('Qwen3.5 · DMA-BUF 成分随时间变化' + run_note, x=.075, ha='left', y=.98, fontsize=19, weight='bold')
    fig.text(.075, .925, '相对进程启动前基线新增的 hiaiserver DMA-BUF；权重与 KV 为证据匹配归属', color='#475569')
    bars(axes[0], rows, DMA_COMPONENTS, GIB, time_key='dma_elapsed_s')
    axes[0].set_ylabel('DMA-BUF 分配量（GiB）')
    axes[0].set_xlabel('')
    axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.1), ncol=4, frameon=False, fontsize=9)
    bars(axes[1], rows, DMA_COMPONENTS[1:-1], MIB, time_key='dma_elapsed_s')
    axes[1].set_ylabel('已归类的非权重分配量（MiB）')
    positive_kv = [r['kv_candidate_bytes'] for r in rows if r['kv_candidate_bytes'] > 0]
    if positive_kv:
        usual_kv = Counter(positive_kv).most_common(1)[0][0]
        peak = max(rows, key=lambda r: r['kv_candidate_bytes'])
        if peak['kv_candidate_bytes'] > usual_kv * 1.05:
            axes[1].annotate(f"KV 采样上涨：{peak['kv_candidate_bytes']/MIB:.2f} MiB",
                             xy=(peak['dma_elapsed_s'], peak['kv_candidate_bytes']/MIB),
                             xytext=(peak['dma_elapsed_s']+10, peak['kv_candidate_bytes']/MIB+25),
                             arrowprops=dict(arrowstyle='->', color='#9a5716'), fontsize=9,
                             bbox=dict(facecolor='white', alpha=.92, edgecolor='none'))
    axes[1].text(.01, .94, '放大查看：KV / 线性状态 / feature map（未归属见上图）', transform=axes[1].transAxes,
                 va='top', fontsize=10, bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
    fig.text(.075, .045, f'同尺寸歧义留在灰色，灰色也可能含其他客户端。Feature map 不等于全部 workspace。{interval_text} 快照仍可能漏掉短暂峰值。',
             fontsize=9, color='#475569')
    if timing_warning:
        fig.text(.075, .015, timing_warning, fontsize=9, color='#9a5716')
    for extension in ('png', 'svg'):
        fig.savefig(root / (f'dmabuf-composition-{interval_label}.' + extension), dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(figure_width, 4.7))
    fig.subplots_adjust(top=.75, bottom=.22, left=.075, right=.98)
    fig.suptitle('Qwen3.5 · KV 与线性状态有效载荷' + run_note, x=.075, ha='left', y=.98, fontsize=19, weight='bold')
    fig.text(.075, .90, '源码分配账本在 DMA 采样时刻的状态；非驱动分配量，不与 DMA/PSS 相加', color='#475569')
    bars(ax, rows, [('ledger_kv_payload_bytes','KV cache','#ef9b32'),
                   ('ledger_linear_conv_payload_bytes','Conv 状态','#c85c72'),
                   ('ledger_linear_recurrent_payload_bytes','Recurrent 状态','#8a6c42')], MIB, time_key='dma_elapsed_s')
    ax.set_ylabel('有效载荷（MiB）')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.10),ncol=3,frameon=False)
    fig.text(.075,.04,'原始 alloc/free 事件保留短暂峰值；本图仅展示采样时刻值，可能漏掉短暂共存。',fontsize=9,color='#475569')
    fig.savefig(root/'state-payload-250ms.png',dpi=170)
    fig.savefig(root/'state-payload-250ms.svg')
    plt.close(fig)

    data = [r for r in rows if r['pss_valid']]
    fig, axes = plt.subplots(2, 1, figsize=(figure_width, 8), sharex=True)
    fig.subplots_adjust(top=.78, bottom=.13, hspace=.36, left=.075, right=.98)
    fig.suptitle('Qwen3.5 · 文件页与匿名页的 PSS 构成' + run_note, x=.075, ha='left', y=.98, fontsize=19, weight='bold')
    fig.text(.075, .925, '测试进程 · /proc/<pid>/smaps_rollup · PSS 口径', color='#475569')
    bars(axes[0], data, PSS_COMPONENTS, MIB)
    axes[0].set_ylabel('PSS（MiB）')
    axes[0].set_xlabel('')
    axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1.1), ncol=4, frameon=False, fontsize=9)
    bars(axes[1], data, PSS_COMPONENTS, 1, percent=True)
    axes[1].set_ylabel('占总 PSS 的比例（%）')
    axes[1].set_ylim(0, 100)
    fig.text(.075, .045, '共享内存和统计余差很小，仍保留在 CSV 中。进程未启动/已退出时留空；PSS 与 DMA-BUF 分配量不能直接相加。',
             fontsize=9, color='#475569')
    if timing_warning:
        fig.text(.075, .015, timing_warning, fontsize=9, color='#9a5716')
    for extension in ('png', 'svg'):
        fig.savefig(root / (f'pss-composition-{interval_label}.' + extension), dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--allow-irregular-sampling', action='store_true',
                        help='Keep actual timestamps and visibly report occasional gaps; never interpolate. Mean interval must still be within 5%% of target.')
    parser.add_argument('--allow-failed-requests', action='store_true', help='Explicitly render failed/incomplete runs while preserving status')
    parser.add_argument('--allow-slow-sampling', action='store_true', help='Publish degraded sampling with visible unmet-rate label; preserve timestamps without interpolation')
    args = parser.parse_args()
    rows, summary, phases = analyze(args.results, args.allow_irregular_sampling, args.allow_failed_requests, args.allow_slow_sampling)
    plot(args.results, rows, summary, phases)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

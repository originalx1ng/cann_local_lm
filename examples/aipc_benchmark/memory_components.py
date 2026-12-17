"""AIPC memory diagnostics: allocation ledger, procfs residency and driver extents.

These are different accounting domains. They must not be summed into a pie chart.
"""
import csv
import html
import importlib.util
from collections import Counter, defaultdict
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from common import REPO, read_json, read_jsonl, write_json

PROFILING = REPO/'examples/x90_models/profiling'


def module(name):
    spec = importlib.util.spec_from_file_location('aipc_' + name, PROFILING/(name+'.py'))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class DriverSampler:
    def __init__(self, out, device, remote, timeout):
        self.out, self.device, self.remote, self.timeout = out, device, remote, timeout
        self.process = None
        self.log = None

    def start(self):
        # Reuse the established sampler, substituting only the runner PID filename.
        source = (PROFILING/'sample_memory_stream.sh').read_text(encoding='utf-8')
        source = source.replace('memory.pid', 'runner.pid')
        from pss_components import augment_sampler
        source = augment_sampler(source)
        (self.out/'sample_memory_stream.sh').write_text(source, encoding='utf-8', newline='\n')
        with tempfile.TemporaryDirectory(prefix='aipc-sampler-') as tmp:
            shutil.copyfile(self.out/'sample_memory_stream.sh', Path(tmp)/'sample_memory_stream.sh')
            self.device.hdc('file', 'send', 'sample_memory_stream.sh', self.remote+'/', cwd=tmp)
        self.log = (self.out/'sampler-host.log').open('wb')
        self.process = subprocess.Popen([self.device.HDC, '-t', self.device.TARGET, 'shell',
            f'sh {self.remote}/sample_memory_stream.sh {self.remote} 1000 0 {(self.timeout+60)*1000}'],
            stdout=self.log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for _ in range(20):
            if 'READY' in self.device.shell(f'test -f {self.remote}/sampler.ready && echo READY'):
                return
            if self.process.poll() is not None:
                raise RuntimeError('Memory sampler exited before ready; see sampler-host.log')
            time.sleep(.25)
        raise RuntimeError('Memory sampler did not become ready')

    def finish(self, finished, launched):
        try:
            if not self.process:
                return
            if finished:
                self.process.wait(timeout=20)
                if self.process.returncode or 'SAMPLED' not in self.device.shell(
                        f'test -f {self.remote}/sampler.done && echo SAMPLED'):
                    raise RuntimeError('Memory sampling incomplete; retain raw stream')
            elif not launched:
                self.device.shell(f'touch {self.remote}/sampler.stop')
                self.process.wait(timeout=10)
            # A timed-out runner may still be active. Leave the bounded sampler alive.
        finally:
            if self.log:
                self.log.close()


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def clock_alignment(sync, samples):
    if sync.get('proc_uptime_s', -1) >= 0:
        midpoint = (sync['uptime_read_begin_us']+sync['uptime_read_end_us'])/2
        # /proc/uptime is quantized to centiseconds; use the bin midpoint.
        offset = round(midpoint-(sync['proc_uptime_s']+.005)*1e6)
        return dict(proc_uptime_clock='paired_proc_observation', offset_to_monotonic_us=offset,
                    method='Paired same-process /proc/uptime read and monotonic timestamps',
                    timestamp_resolution_us=10000,
                    read_window_us=sync['uptime_read_end_us']-sync['uptime_read_begin_us'],
                    note='Centisecond quantization plus sequential smaps read windows; not an atomic global snapshot.')
    # X90 /proc/uptime can follow MONOTONIC (excluding suspend), while Linux
    # commonly exposes BOOTTIME. The runtime anchor was recorded strictly inside
    # this sampler window: accept only a uniquely consistent clock, never assume.
    begin, end = samples[0]['uptime_s']-.05, samples[-1]['read_end_s']+.05
    fits = [name for name in ('monotonic_us', 'boottime_us') if begin <= sync[name]/1e6 <= end]
    if len(fits) == 1:
        chosen = fits[0]
    elif len(fits) == 2 and abs(sync['monotonic_us']-sync['boottime_us']) <= 10000:
        chosen = 'monotonic_us'
    else:
        raise ValueError('Cannot uniquely align proc uptime to runtime clocks; retain raw time domains')
    return dict(proc_uptime_clock=chosen, offset_to_monotonic_us=sync['monotonic_us']-sync[chosen],
                method='Runtime anchor recorded inside sampler window; reject incompatible/ambiguous clock domains',
                timestamp_resolution_us=10000,
                note='DMA/PSS reads are sequential; retain each sample read_end_s as additional uncertainty.')


def ledger(rows):
    live, current, peaks, unknown, timeline = {}, Counter(), Counter(), [], []
    allocations, artifacts = [], []
    for i, source in enumerate(rows):
        row = dict(source)
        for key in ('sequence', 'time_us', 'context', 'object', 'bytes'):
            row[key] = int(row[key])
        if row['sequence'] != i or row['category'] == 'trace.dropped':
            raise ValueError('Incomplete memory ledger')
        action, category, obj = row['action'], row['category'], row['object']
        if action == 'alloc':
            if obj in live or row['bytes'] < 0:
                raise ValueError('Duplicate allocation or negative size')
            live[obj] = row
            current[category] += row['bytes']
            peaks[category] = max(peaks[category], current[category])
            allocations.append(row)
        elif action == 'free':
            alloc = live.pop(obj, None)
            if alloc:
                category = alloc['category']
                current[category] -= alloc['bytes']
        elif action == 'unknown':
            unknown.append(row)
        elif action == 'artifact':
            artifacts.append(row)
        if action in ('alloc', 'free'):
            timeline.append(dict(time_us=row['time_us'], category=category, bytes=current[category]))
    if not rows:
        raise ValueError('Empty memory ledger')
    return dict(category_peak_bytes=dict(peaks), live_at_exit=list(live.values()),
                unknown=unknown, artifacts=artifacts, allocations=allocations, timeline=timeline)


def allocation_window_peak(timeline, category, start, end):
    rows = [r for r in timeline if r['category'] == category]
    if not rows:
        return None
    before = [r for r in rows if r['time_us'] <= start]
    initial = before[-1]['bytes'] if before else 0
    return max([initial]+[r['bytes'] for r in rows if start < r['time_us'] <= end])


def driver_data(root):
    unpack = module('stream_samples').unpack_stream
    parse = module('analyze_driver_memory').parse_dma
    dest = root/'driver-samples'
    dest.mkdir(exist_ok=True)
    count = unpack(root/'driver-samples.raw', dest)
    before_text = (root/'dma_before.txt').read_text(encoding='utf-8')
    after_text = (root/'dma_after.txt').read_text(encoding='utf-8')
    valid_dump = lambda text: 'Dma-buf Objects:' in text and 'exp_task_comm' in text
    before, after = parse(before_text), parse(after_text)
    seen, data, buffers = {}, [], []
    for index in range(count):
        sample = read_json(dest/f'{index:04d}.json')
        dma = parse(sample.get('dma_buf', ''))
        valid = valid_dump(sample.get('dma_buf', ''))
        buffers.append(dma)
        for inode, item in dma.items():
            seen[inode] = item
        row = dict(uptime_s=sample['begin'], read_end_s=sample['end'], pid=sample['pid'],
                   process_pss_bytes=None, process_rss_bytes=None, dma_valid=valid)
        for key, name in [('Pss', 'process_pss_bytes'), ('Rss', 'process_rss_bytes')]:
            value = re.search(r'^'+key+r':\s+(\d+) kB', sample.get('smaps_rollup', ''), re.M)
            if value:
                row[name] = int(value[1])*1024
        for phase in ('prefill', 'decode'):
            row[phase+'_feature_map_bytes'] = sum(b['bytes'] for b in dma.values()
                if b['name'].endswith(f'/{phase}.omc:[fm]')) if valid else None
        data.append(row)
    lifecycle_valid = valid_dump(before_text) and valid_dump(after_text)
    candidates = {i: b for i, b in seen.items() if lifecycle_valid and
                  i not in before and i not in after and b['name'] == 'NULL' and
                  b['exporter_task'] == 'hiaiserver' and b['bytes'] > 200_000_000}
    for row, dma in zip(data, buffers):
        # Zero observed candidates is not proof of zero weight residency.
        row['inferred_weight_candidate_bytes'] = sum(b['bytes'] for i, b in dma.items()
            if i in candidates) if lifecycle_valid and row['dma_valid'] and candidates else None
    remaining = [b for i, b in after.items() if i not in before and b['exporter_task'] == 'hiaiserver']
    summary = dict(samples=count, lifecycle_observable=lifecycle_valid,
                   inferred_weight_candidates=list(candidates.values()), new_service_buffers_after=remaining,
                   named_model_buffers_after=[b for b in after.values()
                       if b['name'].endswith(('/prefill.omc:[fm]', '/decode.omc:[fm]'))],
                   peak_bytes={key: max((r[key] for r in data if r[key] is not None), default=None)
                       for key in ('process_pss_bytes', 'process_rss_bytes', 'prefill_feature_map_bytes',
                                   'decode_feature_map_bytes', 'inferred_weight_candidate_bytes')})
    if data:
        write_csv(root/'driver-memory.csv', data, list(data[0]))
    write_json(root/'driver-summary.json', summary)
    return summary, data


def export(root):
    root = Path(root)
    alloc = ledger(csv_rows(root/'engine-memory.csv'))
    driver, samples = driver_data(root)
    peak = alloc['category_peak_bytes']
    records = read_jsonl(root/'records.jsonl') if (root/'records.jsonl').exists() else []
    request_peaks = {r['id']: {category: allocation_window_peak(alloc['timeline'], category, r['start_us'], r['end_us'])
                             for category in ('kv.buffer', 'tensor.buffer')}
                     for r in records if 'start_us' in r}
    request_kv = max((p['kv.buffer'] for p in request_peaks.values() if p['kv.buffer'] is not None), default=None)
    components = [
        dict(component='KV cache / lifecycle peak', bytes=peak.get('kv.buffer'), basis='完整进程生命周期的 GetSize 分配峰值，包含 Context 切换；不是驻留量'),
        dict(component='KV cache / request peak', bytes=request_kv, basis='仅 GenerateAsync 到 RequestWait 窗口内的 GetSize 分配峰值；不是驻留量'),
        dict(component='Runtime / tensor buffers', bytes=peak.get('tensor.buffer'), basis='输入输出等引擎可见张量分配峰值；不含内部 workspace'),
        dict(component='Weights / host embedding mapping', bytes=peak.get('embedding.mapped'), basis='embedding mmap 映射长度；不是物理驻留量'),
        dict(component='Weights / host identity mapping', bytes=peak.get('identity.mapped'), basis='token identity mmap 映射长度；不是物理驻留量'),
        dict(component='Weights / NPU candidate', bytes=driver['peak_bytes']['inferred_weight_candidate_bytes'],
             basis='推测：本轮新建、卸载后消失的 >200 MB 匿名 hiaiserver DMA-BUF；不是权威权重标签'),
        dict(component='Runtime / prefill feature map', bytes=driver['peak_bytes']['prefill_feature_map_bytes'],
             basis='驱动命名 [fm] DMA-BUF 分配峰值；不代表全部算子临时空间'),
        dict(component='Runtime / decode feature map', bytes=driver['peak_bytes']['decode_feature_map_bytes'],
             basis='驱动命名 [fm] DMA-BUF 分配峰值；不代表全部算子临时空间'),
        dict(component='Runtime / internal workspace', bytes=None, basis='整图接口未暴露，未知；不能用 RSS 减 KV 推算'),
        dict(component='Process PSS', bytes=driver['peak_bytes']['process_pss_bytes'], basis='smaps_rollup 实测宿主进程物理分摊量；不含独立服务全部内存'),
        dict(component='Process RSS', bytes=driver['peak_bytes']['process_rss_bytes'], basis='smaps_rollup 实测宿主进程驻留量'),
    ]
    result = dict(components=components, ledger=alloc, driver=driver, request_allocation_peak_bytes=request_peaks,
        limitations=['各行口径不同且可能重叠，不相加、不绘制组成百分比。',
                     '除明确标注 request 的行外，峰值覆盖整个进程生命周期，包含加载、预热和 Context 切换。',
                     '外部采样目标 1000 ms；实际时刻和读取结束时刻保留，可能遗漏瞬时峰值。',
                     '本轮含诊断插桩与采样开销，不与正常性能轮次比较。',
                     '进程退出不等于 NPU 驱动复位，也不要求系统文件缓存清空。'])
    payloads = {r['detail']: r['bytes'] for r in alloc['artifacts']
                if r['category'] == 'weights.compiled_file_bytes' and r['bytes'] >= 0}
    candidate = driver['peak_bytes']['inferred_weight_candidate_bytes']
    result['weight_attribution_evidence'] = dict(compiled_payload_bytes=sum(payloads.values()) if payloads else None,
        candidate_peak_bytes=candidate, candidate_buffer_count=len(driver['inferred_weight_candidates']),
        difference_bytes=candidate-sum(payloads.values()) if candidate is not None and payloads else None,
        note='Size/lifetime agreement supports attribution, but does not replace an authoritative driver weight tag.')
    write_json(root/'memory-components.json', result)
    write_csv(root/'memory-components.csv', components, ['component', 'bytes', 'basis'])
    write_csv(root/'allocation-timeline.csv', alloc['timeline'], ['time_us', 'category', 'bytes'])
    export_trace(root, alloc, samples)
    plot_components(root, components)
    esc = html.escape
    body = ''.join('<tr><td>'+esc(r['component'])+'</td><td>'+('未知' if r['bytes'] is None else f'{r["bytes"]/1048576:.2f}')+
                   '</td><td>'+esc(r['basis'])+'</td></tr>' for r in components)
    page = '<!doctype html><meta charset="utf-8"><title>内存分项</title><style>body{font:16px system-ui;margin:40px;max-width:1200px}table{border-collapse:collapse}td,th{padding:14px;border:1px solid #ccc;text-align:left}</style><h1>内存分项（各口径不可相加）</h1>'
    page += '<p>'+esc(' · '.join(result['limitations']))+'</p>'
    page += '<figure style="margin:24px 0"><img style="max-width:100%" src="figures/memory-components.svg" alt="内存分项柱状图：固定颜色区分成分，不同计量口径分面展示"><figcaption>各成分固定配色；柱顶标注数值。未知项不绘制为 0，各面板独立计量。</figcaption></figure>'
    page += '<table><tr><th>成分 / 观测范围</th><th>峰值 MiB</th><th>测量口径</th></tr>'+body+'</table>'
    evidence = result['weight_attribution_evidence']
    if evidence['difference_bytes'] is not None:
        page += '<p>权重归属佐证：'+str(evidence['candidate_buffer_count'])+' 块候选缓冲区的峰值合计，与编译权重文件逻辑大小相差 '+str(evidence['difference_bytes'])+' bytes。大小和生命周期接近只能支持推测，不能证明每块内存的权威用途。</p>'
    page += '<p><a href="report.html">请求指标</a> · <a href="memory-components.csv">分项 CSV</a> · <a href="memory-components.json">完整台账</a> · <a href="trace-memory.json">Perfetto trace</a> · <a href="reset.json">环境复位检查</a> · <a href="figures/memory-components.pdf">论文图 PDF</a></p>'
    (root/'memory-components.html').write_text(page, encoding='utf-8')
    if (root/'pss-samples.raw').exists():
        from pss_components import export as export_pss
        export_pss(root, result)
    if (root/'lifecycle.json').exists():
        from timing_breakdown import export as export_timing
        export_timing(root)
    return result


def plot_components(root, components):
    import os
    os.environ.setdefault('MPLCONFIGDIR', str(root.parent/'.matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Read the same values as the report table. Each metric has a stable color
    # across cases. Overlapping accounting domains are deliberately not stacked.
    values = {row['component']: row['bytes'] for row in components}
    panels = [
        ('Engine allocations', 'MiB', 1048576, [
            ('KV cache / request peak', 'KV cache\nrequest peak', '#0072B2'),
            ('KV cache / lifecycle peak', 'KV cache\nlifecycle peak', '#56B4E9'),
            ('Runtime / tensor buffers', 'Runtime\ntensor buffers', '#E69F00')]),
        ('Runtime feature-map allocations', 'MiB', 1048576, [
            ('Runtime / prefill feature map', 'Prefill\nfeature map', '#CC79A7'),
            ('Runtime / decode feature map', 'Decode\nfeature map', '#7B61A8'),
            ('Runtime / internal workspace', 'Internal\nworkspace', '#8A939C')]),
        ('Weight candidates and host mappings', 'GiB', 1073741824, [
            ('Weights / NPU candidate', 'NPU weights\ninferred allocation', '#009E73'),
            ('Weights / host embedding mapping', 'Host embedding\nmapped length', '#17A2A4'),
            ('Weights / host identity mapping', 'Host token identity\nmapped length', '#87C9A7')]),
        ('Host process physical memory', 'MiB', 1048576, [
            ('Process PSS', 'Process PSS', '#D55E00'),
            ('Process RSS', 'Process RSS', '#A76A3E')]),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.subplots_adjust(left=.08, right=.98, bottom=.13, top=.87, hspace=.55, wspace=.27)
    for axis, (title, unit, scale, entries) in zip(axes.flat, panels):
        heights = [None if values.get(key) is None else values[key]/scale for key, _, _ in entries]
        axis.set_ylim(0, max((v for v in heights if v is not None), default=1)*1.24 or 1)
        axis.set_xlim(-.65, len(entries)-.35)
        for index, ((_, _, color), height) in enumerate(zip(entries, heights)):
            if height is None:
                axis.text(index, .07, 'Not exposed', transform=axis.get_xaxis_transform(),
                          ha='center', fontsize=10, color=color, fontstyle='italic')
                continue
            bars = axis.bar(index, height, width=.56, color=color, zorder=3)
            axis.bar_label(bars, labels=[f'{height:.2f}'], padding=5, fontsize=11, color='#263340')
        axis.set_xticks(range(len(entries)), [label for _, label, _ in entries], fontsize=10)
        axis.set_title(title, loc='left', fontsize=12, fontweight='bold', pad=12)
        axis.set_ylabel(unit, fontsize=11)
        axis.grid(axis='y', alpha=.18, zorder=0)
        axis.spines[['top', 'right']].set_visible(False)
        axis.tick_params(axis='x', length=0, pad=9)
    fig.suptitle('Memory by component\n'+root.name, fontsize=13, y=.97)
    fig.text(.08, .035, 'Peak over process lifetime, except request KV. Different accounting scopes; do not add.\n'
             'Weight attribution is inferred; mapped length is not residency. Unknown workspace is not zero.',
             fontsize=9, color='#56616D', linespacing=1.6)
    dest = root/'figures'
    dest.mkdir(exist_ok=True)
    for suffix in ('svg', 'pdf', 'png'):
        fig.savefig(dest/('memory-components.'+suffix), dpi=180)
    plt.close(fig)


def export_trace(root, alloc, samples):
    records = read_jsonl(root/'records.jsonl') if (root/'records.jsonl').exists() else []
    engine = csv_rows(root/'engine-events.csv')
    if any(r['name'] == 'trace.dropped' for r in engine):
        raise ValueError('Dropped host trace events')
    sync = read_json(root/'runtime.json')
    alignment = clock_alignment(sync, samples)
    write_json(root/'clock-alignment.json', alignment)
    convert = lambda uptime: int(uptime*1e6)+alignment['offset_to_monotonic_us']
    times = [r['time_us'] for r in alloc['timeline']] + [int(r['start_us']) for r in engine]
    times += [convert(s['uptime_s']) for s in samples]
    origin = min(times)
    events = [dict(ph='M', pid=i, name='process_name', args=dict(name=label)) for i, label in
              [(1, 'Measured host spans (not NPU operators)'), (2, 'Request/token callbacks'),
               (3, 'Allocation ledger (not residency)'), (4, 'Driver extents and process PSS (not additive)')]]
    threads = {value: i+1 for i, value in enumerate(sorted({r['thread'] for r in engine}))}
    for row in engine:
        events.append(dict(ph='X', pid=1, tid=threads[row['thread']], name=row['name'], cat=row['phase'],
                           ts=int(row['start_us'])-origin, dur=int(row['duration_us']),
                           args=dict(context=row['context'], original_thread_hash=row['thread'])))
    for row in records:
        if 'start_us' not in row:
            continue
        events.append(dict(ph='X', pid=2, tid=1, name=row['id'], ts=row['start_us']-origin,
                           dur=row['end_us']-row['start_us'], args=dict(status=row['status'])))
        for token in row.get('tokens', []):
            events.append(dict(ph='i', s='t', pid=2, tid=2, name='token callback',
                               ts=token['timestamp_us']-origin, args=token))
    for row in alloc['timeline']:
        events.append(dict(ph='C', pid=3, tid=1, name=row['category'], ts=row['time_us']-origin,
                           args=dict(MiB=row['bytes']/1048576)))
    for row in samples:
        for key in ('process_pss_bytes', 'process_rss_bytes', 'prefill_feature_map_bytes',
                    'decode_feature_map_bytes', 'inferred_weight_candidate_bytes'):
            if row[key] is not None:
                events.append(dict(ph='C', pid=4, tid=1, name=key, ts=convert(row['uptime_s'])-origin,
                                   args=dict(MiB=row[key]/1048576)))
    write_json(root/'trace-memory.json', dict(traceEvents=events, otherData=dict(origin_us=origin, clock_alignment=alignment,
        note='PID/TID are viewer lanes. Driver clock mapping is approximate (uptime resolution and sequential reads).')))

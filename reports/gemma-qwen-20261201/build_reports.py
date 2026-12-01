"""Reproducible, read-only analysis of the two confirmed dialogue captures.

Run with the workspace .venv Python. Only this report directory is written.
"""
from pathlib import Path
import base64
import collections
import csv
import hashlib
import html
import json
import os
import re
import statistics as st

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parent / '.matplotlib-cache'))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
MIB, GIB = 2**20, 2**30
FONT = FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
plt.rcParams.update({'font.family': FONT, 'axes.unicode_minus': False,
                     'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': 'white'})
CASES = {
    'short_single': '短独立', 'short_dialogue_r1': '短对话 R1',
    'short_dialogue_r2': '短对话 R2', 'short_dialogue_r3': '短对话 R3（摘要）',
    'long_single': '长独立', 'long_dialogue_r1': '长对话 R1',
    'long_dialogue_r2': '长对话 R2', 'long_dialogue_r3': '长对话 R3（摘要）',
}
DMA_KEYS = ['weight_candidate_bytes', 'kv_candidate_bytes',
            'linear_conv_candidate_bytes', 'linear_recurrent_candidate_bytes',
            'prefill_fm_bytes', 'decode_fm_bytes']
DMA_NAMES = ['权重候选', 'KV 候选', 'Conv 状态候选', 'Recurrent 状态候选',
             'Prefill feature map', 'Decode feature map']
COLORS = {'prefill': '#167ca7', 'decode': '#e7922d', 'sampling': '#68a57d',
          'other': '#929bb0', 'gemma': '#8c5fb5', 'qwen': '#167ca7'}


def readcsv(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if v == '':
                row[k] = None
            else:
                try:
                    row[k] = int(v)
                except ValueError:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        pass
    return rows


def readjson(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def writecsv(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in rows])


def f(v, digits=3):
    return '—' if v is None else f'{v:,.{digits}f}'


def pct(v):
    return f'{v:.1f}%'


def stats(vals):
    return dict(n=len(vals), mean=st.mean(vals), median=float(np.percentile(vals, 50)),
                p95=float(np.percentile(vals, 95)), min=min(vals), max=max(vals))


def savefig(fig, name):
    fig.savefig(OUT / (name + '.png'), dpi=170, bbox_inches='tight')
    fig.savefig(OUT / (name + '.svg'), bbox_inches='tight')
    plt.close(fig)


class Run:
    def __init__(self, slug, label, path):
        self.slug, self.label, self.path = slug, label, ROOT / path
        p = self.path
        self.events = readcsv(p / 'memory-events.csv')
        self.metrics = readcsv(p / 'memory-metrics.csv')
        self.requests = readcsv(p / 'request-analysis.csv')
        self.samples = readcsv(p / 'memory-composition-250ms.csv')
        self.ledger = readcsv(p / 'memory-memory.csv')
        self.tokens = readcsv(p / 'memory-tokens.csv')
        self.overlap = readcsv(p / 'kv-overlap-audit.csv')
        self.capture = readjson(p / 'capture.json')
        self.model = readjson(p / 'deployed-model.json')
        self.mem = readjson(p / 'memory-summary.json')
        self.comp = readjson(p / 'memory-composition-summary.json')
        self.validation = readjson(p / 'validation.json')
        self.clocks = {r['event']: r['monotonic_us'] for r in readcsv(p / 'memory-clock.csv')}
        self.origin = self.clocks['process.start']
        self.load_start = self.sec(self.clocks['model.load.begin'])
        self.load_end = self.sec(self.clocks['model.load.end'])
        self.unload_end = self.sec(self.clocks['model.unload.end'])
        self.last_end = self.sec(self.metrics[-1]['end_us'])
        self.cleanup_window = self.unload_end - self.last_end
        self.pss = [s for s in self.samples if s['pss_valid'] == 1]
        for s in self.samples:
            s['known_dma_bytes'] = sum(s.get(k, 0) for k in DMA_KEYS)
        self.groups = collections.defaultdict(list)
        for r, m in zip(self.requests, self.metrics):
            r['status'] = m['status']
            assert r['request_id'] == m['request_id']
            own = [e for e in self.events if e['context'] == m['context']
                   and m['start_us'] <= e['start_us'] <= m['end_us']]
            r['other_ms'] = r['request_ms'] - r['prefill_ms'] - r['decode_ms'] - r['sampling_ms']
            assert r['other_ms'] >= 0
            for key, name, phase in [('prefill_ms', 'scheduler.step', 'prefill'),
                                     ('decode_ms', 'scheduler.step', 'decode'),
                                     ('backend_ms', 'backend.run_sync', None),
                                     ('sampling_ms', 'sample.total', None)]:
                actual = sum(e['duration_us'] for e in own if e['name'] == name
                             and (phase is None or e['phase'] == phase)) / 1000
                assert abs(actual - r[key]) < 1e-6, (slug, r['request_id'], key)
            r['decode_ms_per_step'] = r['decode_ms'] / r['decode_steps']
            r['prefill_effective_tok_s'] = r['prefill_tokens'] / (r['prefill_ms'] / 1000)
            self.groups[r['case']].append(r)
        self.total_ms = sum(r['request_ms'] for r in self.requests)
        self.sums = {k: sum(r[k] for r in self.requests) for k in
                     ['prefill_ms', 'decode_ms', 'sampling_ms', 'backend_ms', 'other_ms']}
        self.stepstats = {}
        for phase in ('prefill', 'decode'):
            vals = [e['duration_us']/1000 for e in self.events
                    if e['name'] == 'scheduler.step' and e['phase'] == phase]
            self.stepstats[phase] = stats(vals)
        self.itl = stats([t['interval_us']/1000 for t in self.tokens if t['index'] > 0])
        for s in self.samples:
            assert s['known_dma_bytes'] + s['unattributed_bytes'] == s['new_hiaiserver_dma_bytes']
            if s['pss_valid']:
                assert sum(s[k] for k in ['pss_anon_bytes', 'pss_file_bytes', 'pss_shmem_bytes',
                                          'pss_residual_bytes']) == s['pss_total_bytes']
        assert self.peak('pss_total_bytes')['pss_total_bytes'] == self.comp['pss_peak_bytes']
        assert self.peak('new_hiaiserver_dma_bytes')['new_hiaiserver_dma_bytes'] == self.comp['dma_total_peak_bytes']
        live, current, peaks = {}, collections.Counter(), collections.Counter()
        for a in self.ledger:
            if a['action'] == 'alloc':
                assert a['object'] not in live
                live[a['object']] = (a['category'], a['bytes'])
                current[a['category']] += a['bytes']
                peaks[a['category']] = max(peaks[a['category']], current[a['category']])
            elif a['action'] == 'free':
                cat, size = live.pop(a['object'])
                current[cat] -= size
        assert not live
        assert dict(peaks) == self.mem['category_peak_exposed_bytes']
        assert all(m['status'] == 0 for m in self.metrics) and len(self.metrics) == 16
        assert not any(e['name'] == 'trace.dropped' for e in self.events)
        tr = readjson(p / 'global-trace.json')
        assert tr['otherData']['origin_us'] == self.origin
        self.trace_events = len(tr['traceEvents'])
        writecsv(f'{slug}-requests-derived.csv', self.requests)
        self.stage_memory = []
        for phase in ('load', 'prefill', 'decode', 'post_unload'):
            spans = [(self.sec(e['start_us']), self.sec(e['start_us']+e['duration_us']))
                     for e in self.events if e['name'] == 'scheduler.step' and e['phase'] == phase]
            def inside(t):
                if phase == 'load': return self.load_start <= t <= self.load_end
                if phase == 'post_unload': return t >= self.unload_end
                return any(lo <= t <= hi for lo, hi in spans)
            ds = [s for s in self.samples if inside(s['dma_elapsed_s'])]
            ps = [s for s in self.pss if inside(s['elapsed_s'])]
            self.stage_memory.append(dict(phase=phase, dma_samples=len(ds), pss_samples=len(ps),
                pss_peak_MiB=max((s['pss_total_bytes']/MIB for s in ps), default=None),
                known_dma_peak_MiB=max((s['known_dma_bytes']/MIB for s in ds), default=None),
                unassigned_peak_MiB=max((s['unattributed_bytes']/MIB for s in ds), default=None)))
        writecsv(f'{slug}-stage-memory.csv', self.stage_memory)

    def sec(self, t): return (t - self.origin) / 1e6
    def peak(self, key):
        return max((s for s in self.samples if s.get(key) is not None), key=lambda s: s[key])
    def mean(self, case, key): return st.mean(r[key] for r in self.groups[case])
    def duration(self, name, phase=None):
        return sum(e['duration_us'] for e in self.events if e['name'] == name
                   and (phase is None or e['phase'] == phase)) / 1000


def memory_plot(r):
    fig, axs = plt.subplots(4, 1, figsize=(14, 11), sharex=True,
                            gridspec_kw={'height_ratios': [2, 2, 1.3, .8]})
    x = [s['dma_elapsed_s'] for s in r.samples]
    for key, name, color in [('known_dma_bytes', '已归类 DMA（候选＋feature map）', '#167ca7'),
                             ('unattributed_bytes', '未归属服务 DMA', '#929bb0'),
                             ('new_hiaiserver_dma_bytes', '服务新增 DMA 合计', '#8c5fb5')]:
        axs[0].scatter(x, [s[key]/GIB for s in r.samples], s=4, label=name, color=color)
    axs[0].set_ylabel('DMA-BUF（GiB）'); axs[0].legend(loc='upper left', ncol=3, fontsize=9)
    for key, name, color in [('pss_total_bytes', '进程 PSS', '#167ca7'),
                             ('pss_anon_bytes', '匿名页 PSS', '#e7922d'),
                             ('pss_file_bytes', '文件页 PSS', '#68a57d'),
                             ('swap_pss_bytes', 'SwapPss（单列）', '#8c5fb5')]:
        axs[1].scatter([s['elapsed_s'] for s in r.pss], [s[key]/MIB for s in r.pss], s=4, label=name, color=color)
    pk = r.peak('pss_total_bytes')
    axs[1].annotate(f"全程峰值 {pk['pss_total_bytes']/MIB:.2f} MiB（加载期）",
                    (pk['elapsed_s'], pk['pss_total_bytes']/MIB), xytext=(45, 12),
                    textcoords='offset points', arrowprops={'arrowstyle': '->'})
    axs[1].set_ylabel('进程 PSS（MiB）'); axs[1].legend(ncol=4, fontsize=9, loc='lower right')
    for key, name in zip(DMA_KEYS[1:], DMA_NAMES[1:]):
        if any(s.get(key, 0) for s in r.samples):
            axs[2].scatter(x, [s.get(key, 0)/MIB for s in r.samples], s=4, label=name)
    axs[2].set_ylabel('非权重 DMA（MiB）'); axs[2].legend(ncol=3, fontsize=8, loc='upper right')
    for phase, y in [('prefill', 1), ('decode', 0)]:
        spans = [(r.sec(e['start_us']), e['duration_us']/1e6) for e in r.events
                 if e['name'] == 'scheduler.step' and e['phase'] == phase]
        axs[3].broken_barh(spans, (y-.3, .6), facecolors=COLORS[phase])
    for m in r.metrics:
        axs[3].text(r.sec(m['start_us']), 1.75, str(m['request_id']), fontsize=8)
    axs[3].set_yticks([0, 1], ['Decode', 'Prefill']); axs[3].set_ylim(-.6, 2.2)
    axs[3].set_xlabel('相对进程启动时间（秒）；数字为请求 ID；点为真实采样，不补齐缺失值')
    for ax in axs:
        ax.axvspan(r.load_start, r.load_end, color='#68a57d', alpha=.2)
        ax.axvline(r.unload_end, color='#d65050', linestyle='--', linewidth=1)
        ax.grid(alpha=.15); ax.set_xlim(-2, r.samples[-1]['dma_elapsed_s']+3)
    fig.suptitle(f'{r.label}｜全程内存与推理阶段\n实际平均采样间隔 {r.comp["interval_s"]["mean"]*1000:.1f} ms；DMA 与 PSS 不相加', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .95)); savefig(fig, r.slug+'-memory')

    fig, axs = plt.subplots(2, 2, figsize=(14, 7))
    for j, (lo, hi, title) in enumerate([(0, r.load_end+2, '启动及加载'),
                                        (r.last_end-.6, r.unload_end+2.2, '末请求结束与清理')]):
        ds = [s for s in r.samples if lo <= s['dma_elapsed_s'] <= hi]
        ps = [s for s in r.pss if lo <= s['elapsed_s'] <= hi]
        for key, label in [('weight_candidate_bytes','权重候选'),('unattributed_bytes','未归属')]:
            axs[0,j].scatter([s['dma_elapsed_s'] for s in ds], [s[key]/GIB for s in ds], s=20, label=label)
        axs[1,j].scatter([s['elapsed_s'] for s in ps], [s['pss_total_bytes']/MIB for s in ps], label='PSS', s=20)
        for ax in axs[:,j]:
            if j == 0:
                ax.axvspan(r.load_start, r.load_end, color='#68a57d', alpha=.18, label='加载跨度')
            else:
                ax.axvline(r.last_end, color='#e7922d', linestyle=':', label='末请求结束')
                ax.axvline(r.unload_end, color='#d65050', linestyle='--', label='卸载结束')
            ax.grid(alpha=.2); ax.set_xlim(lo, hi); ax.legend(fontsize=8)
        axs[0,j].set_title(title); axs[1,j].set_xlabel('相对进程启动时间（秒）')
    axs[0,0].set_ylabel('DMA（GiB）'); axs[1,0].set_ylabel('PSS（MiB）')
    fig.suptitle(r.label+'｜加载／清理窗口放大（采样点无法精确定位卸载开始）')
    fig.tight_layout(); savefig(fig, r.slug+'-lifecycle')


def performance_plot(r):
    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(r.requests)); bottom = np.zeros(len(x))
    for key, label, color in [('prefill_ms','Prefill',COLORS['prefill']),
                              ('decode_ms','Decode',COLORS['decode']),
                              ('sampling_ms','CPU 采样',COLORS['sampling']),
                              ('other_ms','提交／后处理等余量',COLORS['other'])]:
        vals = np.array([a[key]/1000 for a in r.requests])
        ax.bar(x, vals, bottom=bottom, label=label, color=color); bottom += vals
    ax.scatter(x, [a['ttft_ms']/1000 for a in r.requests], marker='D', s=24, color='#b33045', label='TTFT（叠加标记）', zorder=5)
    ax.set_xticks(x, [f"#{a['request_id']} {CASES[a['case']]}\n重复 {a['repeat']}" for a in r.requests], rotation=42, ha='right')
    ax.set_ylabel('秒'); ax.legend(ncol=5, fontsize=9); ax.grid(axis='y', alpha=.2)
    ax.set_title(r.label+'｜逐请求阶段分解（不含 Context 准备；RunSync 已包含在 Prefill / Decode 内）')
    fig.tight_layout(); savefig(fig, r.slug+'-performance')

    fig, axs = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
    for phase in ['prefill', 'decode']:
        es = [e for e in r.events if e['name'] == 'scheduler.step' and e['phase'] == phase]
        axs[0].scatter([r.sec(e['start_us']) for e in es], [e['duration_us']/1e6 for e in es],
                       s=16, color=COLORS[phase], label=phase)
    axs[0].set_ylabel('单步耗时（秒）'); axs[0].legend()
    axs[1].scatter([s['dma_elapsed_s'] for s in r.samples], [s['unattributed_bytes']/GIB for s in r.samples], s=5, color='#929bb0')
    axs[1].set_ylabel('未归属 DMA（GiB）')
    ts = np.array([s['elapsed_s'] for s in r.samples])
    axs[2].scatter(ts[1:], np.diff(ts)*1000, s=6, label='实测间隔')
    axs[2].axhline(250, linestyle='--', color='#d65050', label='目标 250 ms')
    axs[2].set_ylabel('采样间隔（ms）'); axs[2].legend(); axs[2].set_xlabel('相对进程启动时间（秒）')
    for ax in axs: ax.grid(alpha=.15)
    fig.suptitle(r.label+'｜单步时延与采样环境（同时间变化不构成因果证据）')
    fig.tight_layout(); savefig(fig, r.slug+'-drift')


def render_html(md, basename):
    # Minimal renderer for this generator's controlled Markdown subset.
    def inline(s):
        s = html.escape(s)
        s = re.sub(r'`([^`]+)`', r'<code>\1</code>', s)
        s = re.sub(r'\*\*([^*]+)\*\*', r'<strong>\1</strong>', s)
        s = re.sub(r'\[([^\]]+)\]\(([^)]+)\)', r'<a href="\2">\1</a>', s)
        return s
    lines, blocks, i = md.splitlines(), [], 0
    while i < len(lines):
        s = lines[i]
        if not s.strip(): i += 1; continue
        if s.startswith('|'):
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                if not re.match(r'^\|[-: |]+\|$', lines[i]): rows.append([c.strip() for c in lines[i].strip('|').split('|')])
                i += 1
            blocks.append('<div class="scroll"><table>' + ''.join('<tr>'+''.join(f'<{tag}>'+inline(c)+f'</{tag}>' for c in row)+'</tr>' for j,row in enumerate(rows) for tag in ['th' if j==0 else 'td'])+'</table></div>')
            continue
        im = re.match(r'!\[([^]]*)\]\(([^)]+)\)', s)
        if im:
            data = base64.b64encode((OUT / im[2]).read_bytes()).decode()
            blocks.append(f'<figure><img alt="{html.escape(im[1])}" src="data:image/png;base64,{data}"><figcaption>{inline(im[1])}</figcaption></figure>')
        elif s.startswith('#'):
            n = len(s)-len(s.lstrip('#')); blocks.append(f'<h{n}>'+inline(s[n:].strip())+f'</h{n}>')
        elif s.startswith('- '): blocks.append('<p class="bullet">• '+inline(s[2:])+'</p>')
        else: blocks.append('<p>'+inline(s)+'</p>')
        i += 1
    css = 'body{font-family:Segoe UI,Microsoft YaHei,sans-serif;max-width:1220px;margin:40px auto;padding:0 24px;color:#223047;line-height:1.75;background:#fff}h1{font-size:30px}h2{margin-top:40px;border-bottom:2px solid #e5eaf1;padding-bottom:8px}p{margin:12px 0}table{border-collapse:collapse;width:100%;font-size:13px}th{background:#edf3f8;text-align:left}th,td{padding:8px 10px;border:1px solid #dbe2ea}tr:nth-child(even){background:#f8fafc}.scroll{overflow:auto}img{max-width:100%;height:auto}figure{margin:24px 0}figcaption{font-size:12px;color:#5e6b7b}code{background:#eef2f5;padding:2px 5px;word-break:break-all}a{color:#167ca7}.bullet{margin-left:12px}@media print{body{margin:0;max-width:none}h2{break-after:avoid}figure,table{break-inside:avoid}}'
    (OUT / (basename+'.md')).write_text(md, encoding='utf-8')
    (OUT / (basename+'.html')).write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(lines[0].lstrip('# '))+'</title><style>'+css+'</style><body>'+''.join(blocks)+'</body></html>', encoding='utf-8')


def single_report(r):
    memory_plot(r); performance_plot(r)
    pk = r.peak('pss_total_bytes'); dma = r.peak('new_hiaiserver_dma_bytes')
    total_s = r.total_ms / 1000
    rows = [[k, f(v/1000), pct(v/r.total_ms*100)] for k,v in
            [('Prefill scheduler.step', r.sums['prefill_ms']), ('Decode scheduler.step', r.sums['decode_ms']),
             ('CPU sample.total', r.sums['sampling_ms']), ('其余请求墙钟余量', r.sums['other_ms'])]]
    md = [f'# {r.label} trace 性能与内存分析报告',
          f'分析日期：2026-12-01。原始目录：`{r.path.as_posix()}`。报告仅新增派生文件，不修改原始 trace。',
          '## 主要发现',
          f'- 完成 16/16 个请求，全部成功；累计请求墙钟 {total_s:.3f} s，加载总墙钟 {(r.load_end-r.load_start)*1000:.3f} ms。每个场景仅重复两次。',
          f'- 后端 RunSync 累计 {r.sums["backend_ms"]/1000:.3f} s，占请求总墙钟 {r.sums["backend_ms"]/r.total_ms*100:.2f}%；它是主机调用等待跨度，不能解读为 NPU 算子纯计算时间。',
          f'- 进程 PSS 采样峰值 {pk["pss_total_bytes"]/MIB:.3f} MiB，出现在 t={pk["elapsed_s"]:.3f} s 的加载期。服务新增 DMA 峰值 {dma["new_hiaiserver_dma_bytes"]/GIB:.3f} GiB；模型权重候选峰值 {r.peak("weight_candidate_bytes")["weight_candidate_bytes"]/GIB:.3f} GiB。两种内存口径不相加。',
          '- 没有卸载开始打点或独立权重卸载 span，无法精确给出权重卸载耗时；末请求至卸载结束的窗口、采样回落和账本释放在下文分开列出。',
          '## 实验口径与可解释范围',
          f'同一 X90 设备（{r.capture["target"]}），短独立／短三轮／长独立／长三轮各两次。prefill 按 64 token 分块，decode 为 1 token；输出上限 24 token。Context 准备不计入 TTFT；TTFT 从生成提交前到第一个可见 token 回调。模型只加载一次；启动预留约 2 s、请求间 500 ms 留白和卸载后约 2 s 保留时间不属于推理耗时。摘要预先写好，其生成成本不计入。',
          f'模型配置摘录：`{json.dumps({k:r.model.get("model_config",{}).get(k) for k in ["model_type","hidden_size","num_hidden_layers","kv_cache_max_len","kv_cache_type","prefill_len"]}, ensure_ascii=False)}`。不同采集的 tokenizer、输出、引擎构建和缓存策略不同；本报告描述该次诊断运行。',
          ('Gemma 的 4 次 R2 均命中前缀缓存：短 R2 复用 82 token，长 R2 复用 416 token；R3 摘要轮重建 Context 并全量 prefill。全部输出 24 token，均达到上限，不能据此判断回答质量或完整性。' if r.slug=='gemma' else
           'Qwen3.5 的 4 次 R2 保留 Context／缓冲分配，但 reused_tokens 全为 0。线性注意力路径关闭 prompt cache，每个请求重置线性状态并全量 prefill；不能把 R2 看作缓存命中。输出为 18–24 token，部分因终止标记提前结束。'),
          '## 加载、权重与清理',
          table(['打点 / 阶段','耗时 ms','解释'],
                [['model.load.begin → end', f((r.load_end-r.load_start)*1000),'端到端加载墙钟']]+
                [[e['name']+' / '+e['phase'],f(e['duration_us']/1000),
                  '与模型加载并发，不能相加' if e['name']=='load.tokenizer' else
                  '父跨度，包含子阶段' if e['name'] in ['load.model','load.pipeline'] else
                  'mmap 建立／元数据；不代表全表驻留' if e['name'] in ['load.embedding','load.token_identity'] else '主机实测跨度']
                 for e in r.events if e['name'].startswith('load.')]),
          f'两个 load.weights 子跨度之和为 {r.duration("load.weights"):.3f} ms，包含后端加载接口及该跨度内诊断；不等于冷盘读取带宽测量。未控制 OS 文件缓存，因此不能认定为冷启动。Tokenizer 在另一线程并行加载，不能加到 pipeline 总时长上。',
          table(['权重相关量','MiB','性质'],
                [[x['phase']+' 编译权重文件',f(x['bytes']/MIB),'文件有效载荷；不等于物理驻留'] for x in r.mem['compiled_weight_file_payloads']] +
                [[k,f(v/MIB),'映射长度；不等于已驻留 PSS'] for k,v in r.mem['category_peak_exposed_bytes'].items() if 'mapped' in k] +
                [['DMA 权重候选峰值',f(r.peak('weight_candidate_bytes')['weight_candidate_bytes']/MIB),'大小与生命周期归类；缺少 tensor→inode 直接证据']]),
          f'末请求在 t={r.last_end:.6f} s 结束，卸载结束标记在 t={r.unload_end:.6f} s，两者相隔 **{r.cleanup_window*1000:.3f} ms**。该窗口含末请求结果/句柄销毁、固定 500 ms sleep、Context / Executor 销毁及调度等。扣除固定 500 ms 后为 **{(r.cleanup_window-.5)*1000:.3f} ms**，只是其余清理和调度开销的合并上界，不能标成权重卸载耗时。',
          f'源码分配账本 {r.mem["allocation_events"]} 次分配全部配对释放，退出遗留 0；这仅证明已观测对象闭合，不能覆盖后端隐藏池或证明全系统无泄漏。卸载后最后 DMA 快照：权重候选 {r.samples[-1]["weight_candidate_bytes"]/MIB:.3f} MiB，已归类合计 {r.samples[-1]["known_dma_bytes"]/MIB:.3f} MiB，未归属 {r.samples[-1]["unattributed_bytes"]/GIB:.3f} GiB。',
          f'![加载和清理窗口]({r.slug}-lifecycle.png)',
          '## 推理阶段性能', table(['互斥顶层项','累计 s','占请求墙钟'],rows),
          f'上表相加等于累计请求时长 {total_s:.6f} s。Prefill / Decode 内含 forward、assemble 和 backend.run_sync；sample.total 在 scheduler.step 之外。不能再次叠加 RunSync 或父子事件。其余项由请求总墙钟减去三类互斥跨度得到，包含提交、排队、后处理及打点间隙。',
          table(['场景（n=2）','输入 / 复用 / prefill token 均值','块数','输出均值','TTFT s','Prefill s','Decode s','Decode ms/步','总时长 s'],
                [[CASES[c],'/'.join(f(r.mean(c,k),1) for k in ['input_tokens','reused_tokens','prefill_tokens']), f(r.mean(c,'prefill_chunks'),0), f(r.mean(c,'output_tokens'),1),
                  *[f(r.mean(c,k)/1000) for k in ['ttft_ms','prefill_ms','decode_ms']],
                  f(sum(a['decode_ms'] for a in rs)/sum(a['decode_steps'] for a in rs),1), f(r.mean(c,'request_ms')/1000)] for c,rs in r.groups.items()]),
          f'![逐请求阶段分解]({r.slug}-performance.png)',
          table(['观测分布','n','平均 ms','P50 ms','P95 ms','最小 ms','最大 ms'],
                [[name,s['n'],*[f(s[k]) for k in ['mean','median','p95','min','max']]] for name,s in
                 [('Prefill chunk',r.stepstats['prefill']),('Decode step',r.stepstats['decode']),('可见 token 间隔 ITL',r.itl)]]),
          f'Decode 执行吞吐 = 步数 / scheduler.step 累计时间 = {1000/r.stepstats["decode"]["mean"]:.3f} step/s；它不含 CPU 采样和其他间隙。ITL 用 memory-tokens.csv 中 index>0 的回调间隔计算，排除 TTFT，也不含不可见终止 token。P95 是本次观测点的描述性分位数，非重复实验置信区间。',
          table(['细分事件（包含关系，勿求和）','累计 ms'], [[n,f(r.duration(n))] for n in
                ['tokenizer.encode','context.create','context.set','embedding.fill','embedding.identity','forward.assemble','forward.diagnostics_before','forward.diagnostics_after','sample.total','sample.top_k','sample.softmax','sample.logits_convert','linear_state.reset_lane']]),
          f'CPU sampling 中 top_k 占 {r.duration("sample.top_k")/r.duration("sample.total")*100:.1f}%。整个进程在请求期间累计 user+system CPU 时间 {sum(m["user_us"]+m["system_us"] for m in r.metrics)/1e6:.3f} s（不含 hiaiserver），不能以客户端 CPU 占用低推断 NPU 利用率。',
          '## 内存随时间变化与峰值', f'![全程内存时间轴]({r.slug}-memory.png)',
          table(['指标','峰值 MiB','首次达到峰值 t/s','定位'],
                [[label,f(r.peak(k)[k]/MIB), f(r.peak(k)['elapsed_s' if k.startswith(('pss','swap')) else 'dma_elapsed_s']),r.peak(k)['sample']]
                 for k,label in [('new_hiaiserver_dma_bytes','服务新增 DMA 总量'),('known_dma_bytes','已归类 DMA 合计'),
                                 *zip(DMA_KEYS,DMA_NAMES),('unattributed_bytes','未归属 DMA'),('pss_total_bytes','进程总 PSS'),
                                 ('pss_anon_bytes','匿名页 PSS'),('pss_file_bytes','文件页 PSS'),('swap_pss_bytes','SwapPss')]
                 if any(s.get(k,0) for s in r.samples)]),
          '各分项峰值可能发生在不同时间，不能将这些峰值相加为总峰值。服务新增 DMA 是相对启动前基线新增的 hiaiserver inode，包含未归属缓冲；不等于模型独占内存。PSS 仅含测试客户端进程，不包括 hiaiserver CPU 内存和系统文件缓存。Feature map 不等于全部 workspace。',
          table(['时间窗口','DMA 点数','PSS 点数','PSS 峰值 MiB','已归类 DMA 峰值 MiB','未归属峰值 MiB'],
                [[a['phase'],a['dma_samples'],a['pss_samples'],f(a['pss_peak_MiB']),f(a['known_dma_peak_MiB']),f(a['unassigned_peak_MiB'])] for a in r.stage_memory]),
          '上述阶段归属按采样时间点是否落在加载或 scheduler.step 区间计算。DMA 使用读取窗口中点，PSS 使用其采样时间；读取是非原子的，因此边界附近仅作近似阶段关联。卸载后缺失的 PSS 保持缺失，未填为零。',
          table(['源码账本类别','有效载荷 / 映射峰值 MiB'], [[k,f(v/MIB)] for k,v in r.mem['category_peak_exposed_bytes'].items()]),
          f'每个 Context 的 KV 有效载荷 {next(iter(r.mem["kv_allocated_bytes_by_context"].values()))/MIB:.3f} MiB；新旧 Context 切换时出现 {len(r.overlap)} 次重叠，事件峰值 {r.mem["category_peak_exposed_bytes"]["kv.buffer"]/MIB:.3f} MiB。完整双份峰值仅持续 {min(a["full_peak_ms"] for a in r.overlap):.3f}–{max(a["full_peak_ms"] for a in r.overlap):.3f} ms；250–402 ms 采样很容易漏掉，所以源码事件峰值比周期采样峰值更能反映这种短时占用。',
          '## 采样质量、时序漂移与局限',
          f'相同 long_single 输入的两次 prefill 为 {r.groups["long_single"][0]["prefill_ms"]/1000:.3f} / {r.groups["long_single"][1]["prefill_ms"]/1000:.3f} s，第二次相对第一次变化 {(r.groups["long_single"][1]["prefill_ms"]/r.groups["long_single"][0]["prefill_ms"]-1)*100:+.1f}%。各请求有明显运行间波动；仅两次平均不足以建立稳定基线。',
          f'目标间隔 250 ms；图表窗口内实际平均 {r.comp["interval_s"]["mean"]*1000:.3f} ms，最小 {r.comp["interval_s"]["min"]*1000:.0f} ms，最大 {r.comp["interval_s"]["max"]*1000:.0f} ms。DMA {len(r.samples)} 点、有效 PSS {len(r.pss)} 点；采样器跳过 {r.validation["sampler"]["skipped_deadlines"]} 个截止时间，单次读取最长 {r.comp["max_read_duration_ms"]:.0f} ms。周期采样峰值是已观测下界，未覆盖瞬时真实上界。',
          ('Qwen 本轮平均间隔未达到目标，后期存在约 500 ms 采样段；不能将文件名中的 250ms 当作实际等间距。未归属 DMA 显著增大且卸载后持续存在，客户端也出现 SwapPss；这些说明采集环境存在干扰线索，但没有证据将 RunSync 变慢直接归因于其他客户端、换页或热降频。' if r.slug=='qwen' else
           'Gemma 平均采样间隔在目标 5% 容差内，仍有偶发漏点。部分 KV 快照与读取中点账本数量不一致，但全部落在读取窗口内允许数量范围，符合非原子读取期间发生 Context 切换的情况。'),
          f'![性能漂移与采样环境]({r.slug}-drift.png)',
          '耗时包含详细打点和内存采集的干扰。trace 没有内核调度、NPU 内部算子或全服务执行轨迹，不能据此定位到某个 NPU 算子、算力或带宽瓶颈。Qwen 的时钟已按采集证据校准为 monotonic，不能直接使用与其相差约 1700 s 的 boottime；本报告统一相对 process.start 对齐。',
          '## 优化优先级',
          '- 优先在负载隔离、温度／频率可记录的条件下复测 RunSync：先关闭高频内存诊断测稳定时延，再独立采集内存；本次主导项位于后端调用等待跨度。',
          ('- 保持连续对话的 Context／前缀缓存；摘要重建会失去已计算前缀，短文本即使变短也未必更快。' if r.slug=='gemma' else
           '- 评估线性注意力状态与 KV 一起安全保存／恢复的缓存方案，先验证正确性；不能仅打开缓存开关。R2 全量 prefill 是长对话 TTFT 的主要结构性成本。'),
          '- top_k=1 的 CPU 采样占用可进一步检查是否能走与现有语义一致的 argmax 快路径；它是次要优化项，不能解决主体 RunSync 时延。',
          '- 增补 model.unload.begin、逐图权重释放和 Executor 销毁 span，并记录 tensor→DMA inode／后端 workspace 归属，补齐卸载耗时与物理内存证据。',
          '## 复核与逐请求明细',
          '重新读取原始事件，逐请求核对 Prefill、Decode、RunSync、Sampling 与已有 CSV 一致；检查 DMA/PSS 分项之和、分配释放配对、源码账本峰值及 trace 时钟原点。全部通过。',
          table(['ID','场景/重复','入/复用/出 token','TTFT ms','Prefill ms','Decode ms','Sampling ms','其他 ms','准备 ms','总时长 ms'],
                [[a['request_id'],CASES[a['case']]+'/'+str(a['repeat']),f"{a['input_tokens']}/{a['reused_tokens']}/{a['output_tokens']}",
                  *[f(a[k]) for k in ['ttft_ms','prefill_ms','decode_ms','sampling_ms','other_ms','context_prepare_ms','request_ms']]] for a in r.requests]),
          f'派生数据：[逐请求 CSV]({r.slug}-requests-derived.csv)、[分阶段内存 CSV]({r.slug}-stage-memory.csv)。原始证据：memory-events.csv、memory-metrics.csv、memory-tokens.csv、memory-memory.csv、memory-clock.csv、memory-composition-250ms.csv、deployed-model.json、profile_dialogue.cpp 与 global-trace.json。完整原始目录见报告开头。',
          '生成脚本：[build_reports.py](build_reports.py)；数值与来源哈希：[analysis-summary.json](analysis-summary.json)。'
    ]
    render_html('\n\n'.join(md), r.slug+'-report')


def comparison(g, q):
    fig, axs = plt.subplots(2, 2, figsize=(15, 10))
    x = np.arange(len(CASES))
    for ax,key,title,scale in [(axs[0,0],'ttft_ms','TTFT（秒）',1000),
                               (axs[0,1],'prefill_ms','Prefill（秒）',1000),
                               (axs[1,0],'decode_ms_per_step','Decode（ms / 步）',1),
                               (axs[1,1],'request_ms','请求总时长（秒；输出数量不同）',1000)]:
        for r,dx in [(g,-.18),(q,.18)]:
            vals=[r.mean(c,key)/scale for c in CASES]
            ax.bar(x+dx, vals, .35, label=r.label,color=COLORS[r.slug])
            for j,c in enumerate(CASES):
                ax.scatter([j+dx]*2,[a[key]/scale for a in r.groups[c]],color='#233047',s=12,zorder=3)
        ax.set_xticks(x,CASES.values(),rotation=35,ha='right'); ax.set_title(title); ax.grid(axis='y',alpha=.2)
    axs[0,0].legend(); fig.suptitle('Gemma / Qwen3.5｜按相同业务场景对比（柱为两次均值，点为原始两次）\n缓存、token 数、采集环境不同；这是本轮观测，不是严格模型 A/B')
    fig.tight_layout(rect=(0,0,1,.94)); savefig(fig,'comparison-performance')
    fig,axs=plt.subplots(2,2,figsize=(14,8))
    for r in [g,q]:
        co=COLORS[r.slug]
        for ax,key,scale,title in [(axs[0,0],'known_dma_bytes',GIB,'已归类 DMA（GiB）'),
                                   (axs[0,1],'unattributed_bytes',GIB,'未归属服务 DMA（GiB）'),
                                   (axs[1,0],'pss_total_bytes',MIB,'客户端 PSS（MiB）'),
                                   (axs[1,1],'swap_pss_bytes',MIB,'SwapPss（MiB）')]:
            ss=r.pss if key.startswith(('pss','swap')) else r.samples
            tk='elapsed_s' if ss is r.pss else 'dma_elapsed_s'
            ax.scatter([s[tk] for s in ss],[s[key]/scale for s in ss],s=4,label=r.label,color=co)
            ax.set_title(title);ax.set_xlabel('各自进程启动后的秒数');ax.grid(alpha=.2)
    axs[0,0].legend();fig.suptitle('内存时间轴对比｜真实采样点；各进程独立对齐，阶段并不同步')
    fig.tight_layout();savefig(fig,'comparison-memory')
    pairs=[]
    for c in CASES:
        a,b=g.mean(c,'ttft_ms'),q.mean(c,'ttft_ms')
        pairs.append(dict(case=c,gemma_ttft_ms=a,qwen_ttft_ms=b,qwen_vs_gemma_ttft_ratio=b/a,
            gemma_prefill_ms=g.mean(c,'prefill_ms'),qwen_prefill_ms=q.mean(c,'prefill_ms'),
            gemma_decode_ms_per_step=g.mean(c,'decode_ms_per_step'),qwen_decode_ms_per_step=q.mean(c,'decode_ms_per_step'),
            gemma_request_ms=g.mean(c,'request_ms'),qwen_request_ms=q.mean(c,'request_ms')))
    writecsv('comparison-scenarios.csv',pairs)
    md=['# Gemma 与 Qwen3.5 trace 对比报告',
        '分析日期：2026-12-01。Gemma 已按用户确认改用 `Gemma4-X90/perf/results/dialogue-250ms-20261130-173030`；Qwen3.5 使用 `Qwen3.5-0.8B-X90/perf/results/dialogue-250ms-20261201-115917`。最初误填的 114430 目录实际也是 Qwen，未纳入本报告。',
        '## 核心结论',
        f'- **本次 Gemma 的 prefill / 首 token 更快，Qwen3.5 的 decode 单步更快。** 全部观测 decode 步加权均值分别为 {g.stepstats["decode"]["mean"]:.1f} 与 {q.stepstats["decode"]["mean"]:.1f} ms/步，Qwen 低 {100*(1-q.stepstats["decode"]["mean"]/g.stepstats["decode"]["mean"]):.1f}%。这不是隔离环境下的模型固有效率结论。',
        f'- Qwen 加载总墙钟 {1000*(q.load_end-q.load_start):.1f} ms，Gemma {1000*(g.load_end-g.load_start):.1f} ms；权重候选 DMA 峰值分别 {q.peak("weight_candidate_bytes")["weight_candidate_bytes"]/GIB:.3f} 与 {g.peak("weight_candidate_bytes")["weight_candidate_bytes"]/GIB:.3f} GiB，Qwen 少 {100*(1-q.peak("weight_candidate_bytes")["weight_candidate_bytes"]/g.peak("weight_candidate_bytes")["weight_candidate_bytes"]):.1f}%。',
        '- **长对话 R2 不能按相同工作量比较。** Gemma 输入 469 token，复用 416，只 prefill 53；Qwen 输入 429，复用 0，prefill 429。Gemma 是 1 个 prefill 块，Qwen 是 7 个。',
        '- Qwen 的服务新增 DMA 大幅受未归属内存影响；不能把其服务合计峰值全部算作模型内存。两份都没有精确权重卸载耗时打点。',
        '## 对比条件与限制',
        table(['条件','Gemma','Qwen3.5','对比较值的影响'],[
            ['采集日期','2026-11-30','2026-12-01','不同时间设备环境'],
            ['成功请求','16/16','16/16','场景覆盖相同'],
            ['业务输入文件','8 个文件哈希相同','8 个文件哈希相同','聊天模板、分词和第二轮真实历史输出不同'],
            ['输出 token','全部 24','18–24','总请求 / decode 累计时长不可直接作为单步速度'],
            ['R2 前缀缓存','4/4 命中','0/4 命中（关闭）','实际 prefill 工作量不同'],
            ['Prefill 块 / Decode 块','64 / 1 token','64 / 1 token','块内实际 token 数与模型执行成本仍不同'],
            ['实际平均采样周期',f(g.comp['interval_s']['mean']*1000)+' ms',f(q.comp['interval_s']['mean']*1000)+' ms','后者未满足 250 ms 目标'],
            ['加载状态','未控制冷 / 热文件缓存','未控制冷 / 热文件缓存','不能以载入耗时换算冷盘带宽'],
            ['重复数','每场景 2 次','每场景 2 次','仅描述观测，不宣称显著性']]),
        '两者引擎二进制 SHA256 不同，诊断代码与模型后端路径也不同。权重文件／映射大小与 DMA 分类不能证明相同精度格式或物理共享关系。本报告不据本地部署名推断未记录的模型参数规模。',
        '## 加载与卸载',
        table(['指标 ms','Gemma','Qwen3.5','Qwen 相对变化'],
              [[name,f(a),f(b),pct((b/a-1)*100)] for name,a,b in [
                  ('完整模型加载',(g.load_end-g.load_start)*1000,(q.load_end-q.load_start)*1000),
                  ('Prefill 图与张量',g.duration('load.graph_and_tensors','load_prefill'),q.duration('load.graph_and_tensors','load_prefill')),
                  ('Prefill 权重',g.duration('load.weights','load_prefill'),q.duration('load.weights','load_prefill')),
                  ('Decode 图与张量',g.duration('load.graph_and_tensors','load_decode'),q.duration('load.graph_and_tensors','load_decode')),
                  ('Decode 权重',g.duration('load.weights','load_decode'),q.duration('load.weights','load_decode')),
                  ('Tokenizer（并发）',g.duration('load.tokenizer'),q.duration('load.tokenizer')),
                  ('末请求结束→卸载结束（混合窗口）',g.cleanup_window*1000,q.cleanup_window*1000)]]),
        '上述加载子阶段存在父子关系或并发，不能直接求和。卸载混合窗口都含固定 500 ms 留白及结果／Context／Executor 清理；无法据此判断哪一模型纯权重卸载更快。两份卸载后的已归类权重 DMA 均归零，源码账本全部释放。',
        '## 场景性能对比',
        table(['场景','Gemma TTFT s','Qwen TTFT s','Q/G TTFT','Gemma prefill s','Qwen prefill s','Gemma decode ms/步','Qwen decode ms/步'],
              [[CASES[a['case']],f(a['gemma_ttft_ms']/1000),f(a['qwen_ttft_ms']/1000),f(a['qwen_vs_gemma_ttft_ratio'],2)+'×',
                f(a['gemma_prefill_ms']/1000),f(a['qwen_prefill_ms']/1000),f(a['gemma_decode_ms_per_step'],1),f(a['qwen_decode_ms_per_step'],1)] for a in pairs]),
        '![场景阶段性能对比](comparison-performance.png)',
        table(['场景','Gemma 输入/复用/prefill/输出均值','Qwen 输入/复用/prefill/输出均值','Gemma 有效 prefill tok/s','Qwen 有效 prefill tok/s'],
              [[CASES[c], '/'.join(f(g.mean(c,k),1) for k in ['input_tokens','reused_tokens','prefill_tokens','output_tokens']),
                '/'.join(f(q.mean(c,k),1) for k in ['input_tokens','reused_tokens','prefill_tokens','output_tokens']),
                f(sum(a['prefill_tokens'] for a in g.groups[c])/(sum(a['prefill_ms'] for a in g.groups[c])/1000),2),
                f(sum(a['prefill_tokens'] for a in q.groups[c])/(sum(a['prefill_ms'] for a in q.groups[c])/1000),2)] for c in CASES]),
        '有效 prefill tok/s 的分母仅为 scheduler.step 时长、分子为实际新计算 token；分词器及尾块 padding 不同，不能解释为等价 FLOPs 吞吐。Decode 图每步 1 token，按 ms/步归一化能排除输出数量差异，但各步历史长度、架构与环境仍不同。',
        f'短独立总时长均值：Gemma {g.mean("short_single","request_ms")/1000:.3f} s，Qwen {q.mean("short_single","request_ms")/1000:.3f} s（输出分别 24 / 19 token）；长独立分别 {g.mean("long_single","request_ms")/1000:.3f} / {q.mean("long_single","request_ms")/1000:.3f} s（均为 24 token）。长独立的 Qwen prefill 明显更慢，抵消了 decode 的优势。',
        f'长 R2 的 TTFT 为 Gemma {g.mean("long_dialogue_r2","ttft_ms")/1000:.3f} s、Qwen {q.mean("long_dialogue_r2","ttft_ms")/1000:.3f} s；这个差距混合了缓存政策、实际计算量和单块时延。Qwen 长摘要 R3 相比本模型 R2，平均 prefill 从 {q.mean("long_dialogue_r2","prefill_ms")/1000:.3f} s 降至 {q.mean("long_dialogue_r3","prefill_ms")/1000:.3f} s，约减少 {100*(1-q.mean("long_dialogue_r3","prefill_ms")/q.mean("long_dialogue_r2","prefill_ms")):.1f}%；但任务文本不同且摘要预先写好，不能当作压缩算法净收益。Gemma R2 已有缓存命中，R3 重建后反而需要更多 prefill。',
        '## 内存对比',
        table(['指标','Gemma','Qwen3.5','口径'],
              [[label,f(g.peak(k)[k]/scale),f(q.peak(k)[k]/scale),note] for k,scale,label,note in [
                  ('weight_candidate_bytes',GIB,'权重候选峰值 GiB','大小＋生命周期推断'),
                  ('known_dma_bytes',GIB,'已归类 DMA 合计峰值 GiB','权重/状态候选＋命名 feature map'),
                  ('new_hiaiserver_dma_bytes',GIB,'服务新增 DMA 峰值 GiB','包括未归属；非模型独占'),
                  ('unattributed_bytes',GIB,'未归属 DMA 峰值 GiB','不能分配给模型'),
                  ('pss_total_bytes',MIB,'客户端 PSS 峰值 MiB','均在加载期'),
                  ('swap_pss_bytes',MIB,'SwapPss 峰值 MiB','独立于驻留 PSS')]] +
              [['每 Context KV 载荷 MiB',f(next(iter(g.mem['kv_allocated_bytes_by_context'].values()))/MIB),f(next(iter(q.mem['kv_allocated_bytes_by_context'].values()))/MIB),'源码账本'],
               ['KV 短时载荷峰值 MiB',f(g.mem['category_peak_exposed_bytes']['kv.buffer']/MIB),f(q.mem['category_peak_exposed_bytes']['kv.buffer']/MIB),'新旧池短时重叠'],
               ['退出后未归属 DMA GiB',f(g.samples[-1]['unattributed_bytes']/GIB),f(q.samples[-1]['unattributed_bytes']/GIB),'不能直接断言模型泄漏']]),
        '![内存时间序列对比](comparison-memory.png)',
        'Qwen 的模型权重候选和客户端 PSS 均明显较小，但运行后段有大量未归属服务 DMA。主机内存、服务 DMA 和权重文件是不同账本，不提供把它们相加得到的“模型总物理内存”，因为那会造成重复计数且归属不完整。',
        'Qwen 的 Conv / Recurrent 状态有效载荷分别 0.84375 / 9 MiB；Gemma 有额外 token-identity 映射。映射长度只表示虚拟地址范围，必须看实际 PSS 或后端物理分配才能评价驻留。两份均存在毫秒级双份 KV 峰值，周期采样不足以完整捕获。',
        '## 可行动建议',
        '- 交互首 token：优先检查 Qwen 全量 prefill 后端以及线性状态缓存方案；复用策略是多轮对话差距的重要来源。Gemma 保持前缀命中更合适，摘要重建需要评估丢失缓存的代价。',
        '- 持续输出：Qwen 本轮 decode ms/步较低；应使用统一输入长度、统一生成步数、隔离负载和更多重复确认优势，而非比较不同输出数量的总时长。',
        '- 内存容量：优先使用已归类权重／状态、客户端 PSS 和账本峰值分别做预算；给未暴露 workspace 和短时 KV 重叠留出余量。先解决 Qwen 未归属 DMA 归属和采样超时，再做严格峰值比较。',
        '- 下一轮增加卸载 begin/end、逐图释放、服务归属、设备温度／频率／负载记录；做独立性能采集与独立内存采集，并交错测试两个模型降低顺序偏差。',
        '## 文件与复核',
        '[Gemma 完整报告](gemma-report.html)；[Qwen3.5 完整报告](qwen-report.html)；[场景对比 CSV](comparison-scenarios.csv)；[机器可读摘要和来源哈希](analysis-summary.json)；[可复现脚本](build_reports.py)。',
        '所有阶段指标由原始事件重新核对；32 个请求的 Prefill / Decode / RunSync / Sampling 均与原始逐请求 CSV 一致，内存分项守恒和分配释放匹配检查通过。图中保留真实时间点，未用插值填补采样空档。'
    ]
    render_html('\n\n'.join(md),'comparison-report')


def main():
    runs=[Run('gemma','Gemma','Gemma4-X90/perf/results/dialogue-250ms-20261130-173030'),
          Run('qwen','Qwen3.5-0.8B','Qwen3.5-0.8B-X90/perf/results/dialogue-250ms-20261201-115917')]
    assert runs[0].capture['input_sha256']==runs[1].capture['input_sha256']
    summary={}
    for r in runs:
        print('Generating',r.label,flush=True)
        single_report(r)
        summary[r.slug]=dict(source=r.path.as_posix(),load_ms=(r.load_end-r.load_start)*1000,
            cleanup_mixed_window_ms=r.cleanup_window*1000,request_total_ms=r.total_ms,
            stage_totals_ms=r.sums,step_statistics_ms=r.stepstats,itl_ms=r.itl,
            sampling_interval_s=r.comp['interval_s'],ledger_peaks_bytes=r.mem['category_peak_exposed_bytes'],
            peaks={k:{'bytes':r.peak(k)[k],'sample':r.peak(k)['sample'],
                      'time_s':r.peak(k)['elapsed_s' if k.startswith(('pss','swap')) else 'dma_elapsed_s']}
                   for k in ['weight_candidate_bytes','known_dma_bytes','unattributed_bytes','new_hiaiserver_dma_bytes','pss_total_bytes','swap_pss_bytes']},
            validation='Passed: 16 requests, event sums, ledger lifecycle/peaks, memory sums, trace origin',
            source_sha256={name:hashlib.sha256((r.path/name).read_bytes()).hexdigest() for name in
                ['capture.json','deployed-model.json','global-trace.json','memory-events.csv','memory-metrics.csv',
                 'memory-tokens.csv','memory-memory.csv','memory-clock.csv','memory-composition-250ms.csv','profile_dialogue.cpp']})
    comparison(*runs)
    (OUT/'analysis-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:{a:v[a] for a in ['load_ms','cleanup_mixed_window_ms','request_total_ms','stage_totals_ms','step_statistics_ms','peaks']} for k,v in summary.items()},ensure_ascii=False,indent=2))


if __name__ == '__main__': main()

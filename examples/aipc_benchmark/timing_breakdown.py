"""Disjoint wall-time phases with nested event details; no double counting."""
import csv
import html
from pathlib import Path
from common import read_json, read_jsonl, write_json


def union(spans):
    result = []
    for begin, end in sorted(spans):
        if end <= begin:
            continue
        if result and begin <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((begin, end))
    return result


def intersection(left, right):
    return union((max(a,c),min(b,d)) for a,b in left for c,d in right if max(a,c)<min(b,d))


def subtract(left, right):
    result = union(left)
    for c,d in union(right):
        updated = []
        for a,b in result:
            if d <= a or c >= b:
                updated.append((a,b))
            else:
                if a < c:
                    updated.append((a,c))
                if d < b:
                    updated.append((d,b))
        result = updated
    return result


def duration(spans):
    return sum(b-a for a,b in union(spans))


LABELS = {
    'load.pipeline':'Pipeline 初始化总跨度', 'load.model':'Prefill / Decode 模型加载',
    'load.graph_and_tensors':'图加载与张量准备', 'linear_state.ensure_tensor':'线性状态张量',
    'load.weights':'加载权重', 'load.weight_inventory':'权重清单与观测',
    'memory.weight_query':'后端权重查询', 'load.tokenizer':'加载 tokenizer（可能并行）',
    'load.embedding':'加载 embedding', 'load.token_identity':'加载 token identity',
    'context.create':'创建 Context', 'kv.ensure_tensor':'准备 KV tensor',
    'context.set':'绑定 Context', 'context.destroy':'销毁 Context',
    'request.submit':'提交请求总跨度', 'tokenize_and_chunk':'分词与第一次切块',
    'tokenizer.encode':'Tokenizer 编码', 'scheduler.step':'调度 step',
    'kv.alloc_slot':'分配 KV slot', 'linear_state.reset_lane':'清零线性状态',
    'embedding.fill':'填充 embedding / token 输入', 'embedding.identity':'填充 token identity',
    'forward':'模型前向总跨度', 'forward.assemble':'前向输入组装', 'assemble':'InputAssembler',
    'mask.fill':'CPU 填充 attention mask', 'kv.advance':'推进 KV 写入位置',
    'forward.diagnostics_before':'前向前诊断', 'backend.run_sync':'后端 RunSync（主机墙钟）',
    'forward.diagnostics_after':'前向后诊断', 'postprocess':'后处理总跨度',
    'sample.total':'采样总跨度', 'sample.logits_convert':'Logits 转换',
    'sample.temperature':'Temperature', 'sample.top_k':'Top-k 复制 / 排序 / 过滤',
    'sample.top_p':'Top-p', 'sample.softmax':'Softmax', 'sample.pick':'选择 token',
    'tokenizer.decode':'Tokenizer 解码', 'callback':'用户流式回调',
}
FORWARD = [('scheduler.step',0),('kv.alloc_slot',1),('linear_state.reset_lane',1),
    ('embedding.fill',1),('embedding.identity',2),('forward',1),('forward.assemble',2),
    ('assemble',3),('mask.fill',4),('kv.advance',4),('forward.diagnostics_before',2),
    ('backend.run_sync',2),('forward.diagnostics_after',2)]
POST = [('postprocess',0),('sample.total',1),('sample.logits_convert',2),
    ('sample.temperature',2),('sample.top_k',2),('sample.top_p',2),('sample.softmax',2),
    ('sample.pick',2),('tokenizer.decode',1),('callback',1)]
SCHEMA = {
    'load': [('load.pipeline',0),('load.model',1),('load.graph_and_tensors',2),
        ('linear_state.ensure_tensor',3),('load.weights',2),('load.weight_inventory',2),
        ('memory.weight_query',3),('load.tokenizer',1),('load.embedding',1),('load.token_identity',1)],
    'warmup': [('context.create',0),('request.submit',0),('scheduler.step',0),('postprocess',0),('context.destroy',0)],
    'prepare':[('context.create',0),('kv.ensure_tensor',1),('context.set',0)],
    'submit':[('request.submit',0),('tokenize_and_chunk',1),('tokenizer.encode',2)],
    'prefill':FORWARD, 'decode':FORWARD, 'post':POST,
    'cleanup':[('context.destroy',0)],
}


def analyze(root):
    life = read_json(root/'lifecycle.json')
    records = read_jsonl(root/'records.jsonl')
    if len(records) != 1:
        raise ValueError('Timing breakdown requires one formal request per process')
    record = records[0]
    required = ['prepare_start_us','start_us','end_us','cleanup_end_us']
    if any(k not in record for k in required):
        raise ValueError('Request lifecycle incomplete; cannot invent stage durations')
    with (root/'engine-events.csv').open(encoding='utf-8-sig', newline='') as stream:
        events = list(csv.DictReader(stream))
    for event in events:
        for key in ('start_us','duration_us','context','step'):
            event[key] = int(event[key])
        event['span'] = (event['start_us'],event['start_us']+event['duration_us'])
    origin, end = life['model_load_begin_us'], life['model_unload_end_us']
    whole, consumed, stages = [(origin,end)], [], []
    request = [(record['start_us'], record['end_us'])]
    formal = [e for e in events if e['context']==record['context_id']]

    def add(key,label,spans):
        nonlocal consumed
        spans = subtract(intersection(spans,whole),consumed)
        consumed = union(consumed+spans)
        stages.append(dict(key=key,label=label,intervals_us=spans,duration_us=duration(spans)))

    def event_spans(name, phase=None):
        return [e['span'] for e in formal if e['name']==name and (phase is None or e['phase']==phase)]

    add('load','模型加载',[(origin,life['model_load_end_us'])])
    add('warmup','预热（8 token）',[(life['warmup_begin_us'],life['warmup_end_us'])])
    add('prepare','Context 与请求前准备',[(record['prepare_start_us'],record['start_us'])])
    submit = intersection(event_spans('request.submit'),request)
    add('submit','提交请求',submit)
    steps = event_spans('scheduler.step')
    if submit and steps:
        gap = [(max(b for a,b in submit),min(a for a,b in steps))]
        add('submit_gap','提交到首步间隔',intersection(gap,request))
    else:
        add('submit_gap','提交到首步间隔（缺少边界）',[])
    add('prefill','Prefill',intersection(event_spans('scheduler.step','prefill'),request))
    add('decode','Decode',intersection(event_spans('scheduler.step','decode'),request))
    add('post','后处理',intersection(event_spans('postprocess'),request))
    add('request_other','请求内其他间隔',request)
    add('cleanup','请求收尾与 Context 销毁',[(record['end_us'],record['cleanup_end_us'])])
    add('unload','模型卸载',[(life['model_unload_begin_us'],end)])
    add('outside','请求外记录与其他间隔',whole)
    assert sum(s['duration_us'] for s in stages) == end-origin
    assert sum(s['duration_us'] for s in stages if s['key'] in ('submit','submit_gap','prefill','decode','post','request_other')) == duration(request)
    rows = []
    for stage in stages:
        rows.append(dict(kind='phase',phase=stage['key'],label=stage['label'],depth=0,
            event='',calls='',duration_ms=stage['duration_us']/1000,
            percent=stage['duration_us']/(end-origin)*100, percent_basis='全程'))
        for name,depth in SCHEMA.get(stage['key'],[]):
            selected = [e for e in events if e['name']==name and
                (intersection([e['span']],stage['intervals_us']) or
                 (e['duration_us']==0 and any(a<=e['start_us']<b for a,b in stage['intervals_us'])))]
            # Report event sums (possibly nested/parallel); these are not extra wall time.
            elapsed = sum(duration(intersection([e['span']],stage['intervals_us'])) for e in selected)
            rows.append(dict(kind='detail',phase=stage['key'],label=LABELS[name],depth=depth,
                event=name,calls=len(selected),duration_ms=elapsed/1000 if selected else None,
                percent=elapsed/stage['duration_us']*100 if selected and stage['duration_us'] else None,
                percent_basis='所属阶段；嵌套 / 并行子项不可相加'))
    return dict(schema='aipc-timing-breakdown/v1',case_id=record['id'],status=record['status'],
        full_duration_ms=(end-origin)/1000,request_duration_ms=duration(request)/1000,
        origin_us=origin,end_us=end,stages=stages,rows=rows,
        note='Only phase rows partition full duration. Details are clipped event sums, nested or concurrent; never sum details. Full window starts at engine load, excludes earlier case preparation/HDC.',
        record=record)


def hierarchy_branches(rows):
    """Presentation-only tree branches; retain measured rows verbatim."""
    ancestor_last = []
    for index, row in enumerate(rows):
        if row['kind'] == 'phase':
            ancestor_last = []
            yield ''
            continue
        depth = row['depth']
        last = True
        for following in rows[index+1:]:
            if following['kind'] == 'phase':
                break
            if following['depth'] <= depth:
                last = following['depth'] < depth
                break
        ancestor_last = ancestor_last[:depth]
        branch = ''.join('   ' if ended else '│  ' for ended in ancestor_last)
        branch += '└─ ' if last else '├─ '
        ancestor_last.append(last)
        yield branch


def export(root):
    root = Path(root)
    result = analyze(root)
    record = result.pop('record')
    write_json(root/'timing-breakdown.json',result)
    with (root/'timing-breakdown.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(result['rows'][0]))
        writer.writeheader(); writer.writerows(result['rows'])
    with (root/'samples.csv').open(encoding='utf-8-sig') as stream:
        metrics = next(csv.DictReader(stream))
    esc = lambda x: html.escape(str(x))
    page = '''<!doctype html><meta charset="utf-8"><title>端到端耗时合并表</title>
<style>body{font:15px system-ui;margin:36px auto;max-width:1320px;line-height:1.55}table{border-collapse:collapse;width:100%}th,td{padding:9px 12px;border:1px solid #ccd}th{background:#253b56;color:white;text-align:left;position:sticky;top:0}.phase{background:#e7eef8;font-weight:700}.num{text-align:right;font-variant-numeric:tabular-nums}.note{background:#f4f5f7;padding:16px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.muted{color:#657080}.hierarchy{display:flex;align-items:baseline}.branch{white-space:pre;font-family:Consolas,"Cascadia Mono",monospace;font-weight:700;color:#56728e;flex:none}.node-label{min-width:0}.node-label .muted{display:block;font-size:12px;overflow-wrap:anywhere}a{color:#245fa3}</style>'''
    page += '<h1>端到端耗时合并表</h1><h2>'+esc(record['id'])+'</h2><p><a href="memory-components.html">内存成分堆叠图</a> · <a href="report.html">请求指标</a> · <a href="../index.html">8 条用例</a></p>'
    page += '<p>状态：<b>'+esc(record['status'])+'</b>；输入 '+str(record['input_tokens'])+' tokens，输出 '+str(record['completion_tokens'])+' tokens；预热单列。'+esc(record.get('error',''))+'</p>'
    page += '<p>'+ ' · '.join(esc(label)+': '+esc(metrics.get(key) or '—') for key,label in [('ttft_ms','TTFT ms'),('e2e_ms','请求 E2E ms'),('tpot_ms','TPOT ms'),('gen_tps','TG TPS')])+'</p>'
    page += '<div class="note">全程为模型加载开始 → 模型卸载结束；不含之前的数据准备、长度对齐或 HDC 传输。仅蓝底主阶段可相加；子项含父子嵌套和线程并行，不重复加总。主阶段占比以全程为分母，子项以所属阶段为分母。缺少事件记为 —，不是 0。RunSync 是主机调用跨度，不能视为 NPU 算子净执行时间。失败用例呈现实际已观测耗时，不混入成功性能汇总。</div>'
    page += '<p class="muted">层级标识：<b>├─</b> 表示同级分支，<b>└─</b> 表示最后一个同级项，<b>│</b> 延续上级分支。</p>'
    page += '<table><thead><tr><th>阶段 / 子项</th><th>观测次数</th><th>耗时 ms</th><th>占比</th></tr></thead><tbody>'
    for row, branch in zip(result['rows'], hierarchy_branches(result['rows'])):
        css = 'phase' if row['kind']=='phase' else ''
        amount = '—' if row['duration_ms'] is None else f"{row['duration_ms']:,.3f}"
        percent = '—' if row['percent'] is None else f"{row['percent']:.3f}%"
        label = esc(row['label'])
        if row['event']:
            label += ' <small class="muted">'+esc(row['event'])+'</small>'
        node = f'<div class="hierarchy"><span class="branch" aria-hidden="true">{branch}</span><span class="node-label">{label}</span></div>'
        page += f'<tr class="{css}"><td>{node}</td><td class="num">{row["calls"]}</td><td class="num">{amount}</td><td class="num" title="{esc(row["percent_basis"])}">{percent}</td></tr>'
    page += f'<tr class="phase"><td>全程合计</td><td></td><td class="num">{result["full_duration_ms"]:,.3f}</td><td class="num">100%</td></tr></tbody></table>'
    page += '<details><summary>实际输入 prompt</summary><pre>'+esc(record['prompt'])+'</pre></details><details><summary>实际输出</summary><pre>'+esc(record.get('output',''))+'</pre></details>'
    page += '<p><a href="timing-breakdown.csv">CSV</a> · <a href="timing-breakdown.json">阶段区间 JSON</a> · <a href="engine-events.csv">原始事件 CSV</a> · <a href="lifecycle.json">生命周期锚点</a> · <a href="trace-memory.json">Trace</a></p>'
    (root/'timing-breakdown.html').write_text(page,encoding='utf-8')
    return result

"""Recompute native benchmark metrics and publish CSV, Markdown and standalone HTML."""
import argparse
from collections import Counter
import csv
import html
import math
from pathlib import Path
from common import read_json, read_jsonl, write_json, SCENARIOS

STATUS_LABELS={'complete':'完整轮完成','smoke_complete':'短测完成（非 80 条正式成绩）',
               'selection_complete':'所选用例完成（自定义协议）','diagnostic_complete':'诊断完成（非正式成绩）','incomplete':'未完成'}
SCENARIO_LABELS=dict(zip(('overall',)+SCENARIOS,('总体','知识问答','指令遵循','长上下文','数学逻辑','代码','通用 Agent','搜索 Agent','多语言')))


def percentile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values: return None
    pos = (len(values) - 1) * q
    lower = math.floor(pos)
    return values[lower] + (values[math.ceil(pos)] - values[lower]) * (pos - lower)


def derive(row, memory=(), baseline=None):
    result = {k:row.get(k) for k in ('id','scenario','dataset','model','status','error','input_tokens',
                                   'completion_tokens','finish_reason','context_id','cache_evidence')}
    result.update(ttft_ms=None, ttft_token_ms=None, e2e_ms=None, tpot_ms=None, gen_tps=None,
                  peak_used_gib=None, memory_peak_increase_gib=None, process_peak_rss_gib=None,
                  physical_read_bytes=None, memory_samples=0, memory_max_gap_ms=None,
                  gen_tps_invalid=None)
    if row.get('status') != 'ok':
        result['gen_tps_invalid'] = 'request_failed'
        return result
    if row.get('input_tokens') != row.get('target_tokens') or row.get('input_tokens') != 1024:
        raise ValueError('Input length mismatch: ' + row['id'])
    if row.get('fresh_context') is not True or row.get('reported_cached_tokens') not in (None, 0):
        raise ValueError('Context/cache contract violated: ' + row['id'])
    tokens = row.get('tokens', [])
    start, end = row['start_us'], row['end_us']
    timestamps = [t['timestamp_us'] for t in tokens]
    if end < start or any(not start <= t <= end for t in timestamps) or timestamps != sorted(timestamps):
        raise ValueError('Invalid token timestamps: ' + row['id'])
    result['timed_tokens'] = len(tokens)
    result['e2e_ms'] = (end - start) / 1000
    if tokens:
        result['ttft_token_ms'] = (timestamps[0] - start) / 1000
        visible = next((t for t in tokens if t.get('text') and not t.get('special', False)), None)
        if visible: result['ttft_ms'] = (visible['timestamp_us'] - start) / 1000
    n = row['completion_tokens']
    if len(tokens) != n:
        # C API suppresses the final EOS/stop callback. Never assign RequestWait
        # to that unobserved token or divide completion count by a shorter window.
        result['gen_tps_invalid'] = 'unobserved_stop_token' if row.get('finish_reason') in (1, 2) else 'token_count_mismatch'
    elif n < 16:
        result['gen_tps_invalid'] = 'completion_too_short'
    elif (timestamps[-1] - timestamps[0]) < 50000:
        result['gen_tps_invalid'] = 'decode_window_too_short'
    else:
        window = (timestamps[-1] - timestamps[0]) / 1e6
        speed = (n - 1) / window
        if speed > 10000: result['gen_tps_invalid'] = 'implausible_tps'
        else:
            result['gen_tps'] = speed
            result['tpot_ms'] = window * 1000 / (n - 1)
    selected = [s for s in memory if start <= s['timestamp_us'] <= end]
    # Endpoint snapshots bracket the request; label them separately from periodic samples.
    snapshots = selected + [row[k] for k in ('memory_before','memory_after') if row.get(k)]
    result['memory_samples'] = len(selected)
    if len(selected) > 1:
        result['memory_max_gap_ms'] = max(b['timestamp_us']-a['timestamp_us'] for a,b in zip(selected, selected[1:])) / 1000
    for source, target in (('system_used_gib','peak_used_gib'),('process_rss_gib','process_peak_rss_gib')):
        values = [s[source] for s in snapshots if s.get(source) is not None]
        if values: result[target] = max(values)
    if baseline is not None and result['peak_used_gib'] is not None:
        result['memory_peak_increase_gib'] = result['peak_used_gib'] - baseline
    before, after = row.get('memory_before', {}).get('physical_read_bytes'), row.get('memory_after', {}).get('physical_read_bytes')
    if before is not None and after is not None and after >= before:
        result['physical_read_bytes'] = after - before
    return result


def aggregate(rows, expected, scenario):
    ok = [r for r in rows if r['status'] == 'ok']
    result = dict(scenario=scenario, expected=expected, recorded=len(rows), valid=len(ok),
                  failed=len(rows)-len(ok), missing=expected-len(rows),
                  n_ttft_valid=sum(r['ttft_ms'] is not None for r in ok),
                  n_gen_tps_valid=sum(r['gen_tps'] is not None for r in ok),
                  n_gen_tps_invalid=sum(r['gen_tps'] is None for r in ok),
                  gen_tps_invalid_reasons=dict(Counter(r['gen_tps_invalid'] for r in ok if r['gen_tps_invalid'])))
    for key in ('ttft_ms','ttft_token_ms','e2e_ms','tpot_ms','gen_tps'):
        result[key+'_p50'] = percentile([r[key] for r in ok], .5)
        result[key+'_p95'] = percentile([r[key] for r in ok], .95)
    for key in ('peak_used_gib','memory_peak_increase_gib','process_peak_rss_gib'):
        values = [r[key] for r in ok if r[key] is not None]
        result[key] = max(values) if values else None
    result['complete'] = len(ok) == expected
    reads=[r['physical_read_bytes'] for r in ok]
    result['physical_read_bytes_total']=sum(reads) if reads and all(v is not None for v in reads) else None
    return result


def summarize(folder):
    folder = Path(folder)
    cases = read_json(folder/'cases.json')
    raw = read_jsonl(folder/'records.jsonl') if (folder/'records.jsonl').exists() else []
    raw = [r for r in raw if not r.get('warmup')]
    expected = {r['id']:r for r in cases['cases']}
    ids = [r['id'] for r in raw]
    if len(ids) != len(set(ids)) or set(ids) - set(expected):
        raise ValueError('Duplicate or unexpected measured sample IDs')
    contexts = [r['context_id'] for r in raw if r.get('status') == 'ok']
    if len(contexts) != len(set(contexts)): raise ValueError('Measured Context was reused')
    for row in raw:
        source = expected[row['id']]
        if row.get('dataset_sha256') != cases['dataset_sha256'] or row.get('task_sha256') != source['task_sha256']:
            raise ValueError('Dataset/task fingerprint mismatch')
        if row.get('scenario') != source['scenario'] or row.get('model') != cases['model']['id']:
            raise ValueError('Model/scenario mismatch')
    memory = read_jsonl(folder/'memory.jsonl') if (folder/'memory.jsonl').exists() else []
    baseline = read_json(folder/'baseline.json').get('system_used_gib') if (folder/'baseline.json').exists() else None
    rows = [derive(r, memory, baseline) for r in raw]
    counts = Counter(r['scenario'] for r in expected.values())
    if cases['scope']=='full_1k' and counts!=Counter({s:10 for s in SCENARIOS}):
        raise ValueError('Full 1K report requires exactly 10 cases in each of 8 scenarios')
    if cases['scope']=='full_1k' and cases['max_tokens'] != 50:
        raise ValueError('Full 1K standard protocol requires max_tokens=50')
    tables = [aggregate(rows, len(expected), 'overall')]
    tables += [aggregate([r for r in rows if r['scenario'] == s], n, s) for s,n in counts.items()]
    warnings = [
        '采用原生 C API 计时，不包含 HTTP 与模板渲染开销；与原 HTTP 基准分栏比较。',
        '每条使用独立 Context；引擎无公开缓存命中 token 计数，保留为空，不伪造零命中报告。',
        '整机内存为 MemTotal−MemAvailable；进程 RSS 另记。目标采样间隔 100ms，实际采样间隔保留。',
        'EOS/stop token 没有回调时，无法得到精确尾 token 时间戳；该请求的生成速度为空。',
        '本轮仅测性能，保留生成回答，但不计算回答正确率。',
        '部署权重大小包含实际引用的 prefill、decode 和 host embedding 文件；不据此推断 NPU 权重驻留或整图量化类型。'
    ]
    if baseline is None: warnings.append('整机内存基线缺失，增量峰值为空。')
    if cases['scope'] != 'full_1k': warnings.append('本轮使用所选用例或自定义协议，不是标准 80 条正式成绩；每场景仅 1 条时，P50/P95 均为该条数值。')
    if cases['scope'] == 'diagnostic': warnings.append('本轮启用诊断采集（具体见 measurement_boundary），性能数值仅供定位，不加入正式性能对比。')
    selected_complete = tables[0]['complete']
    capture = read_json(folder/'capture.json') if (folder/'capture.json').exists() else {}
    runtime = read_json(folder/'runtime.json') if (folder/'runtime.json').exists() else {}
    build = read_json(folder/'build.json') if (folder/'build.json').exists() else {}
    weights = read_json(folder/'weights.json') if (folder/'weights.json').exists() else {}
    if capture.get('exit_code') not in (None, 0): selected_complete = False
    if (folder/'failure.json').exists(): selected_complete = False
    status={'full_1k':'complete','smoke':'smoke_complete','diagnostic':'diagnostic_complete'}.get(cases['scope'],'selection_complete') if selected_complete else 'incomplete'
    result = dict(schema='cann-aipc-report/v1', model=cases['model']['label'], scope=cases['scope'],
                  status=status, dataset_sha256=cases['dataset_sha256'],
                  input_tokens=1024, max_tokens=cases['max_tokens'], baseline_used_gib=baseline,
                  deployed_weight_files_gib=weights.get('total_gib'), weight_resident_gib=None,
                  conditions=dict(target=capture.get('target'),system=capture.get('system'),
                                  started_at=capture.get('started_at'),git_head=build.get('git_head'),
                                  model_load_ms=runtime.get('model_load_ms'),prefill_chunk=runtime.get('prefill_chunk'),
                                  kv_capacity=runtime.get('kv_capacity'),embedding_type=weights.get('embedding_type'),
                                  kv_cache_type=weights.get('kv_cache_type'),
                                  weight_scope=weights.get('scope')),
                  measurement_boundary=cases['measurement_boundary'], warnings=warnings, tables=tables)
    write_json(folder/'summary.json', result)
    for name, data in (('samples.csv',rows),('summary.csv',tables)):
        if data:
            columns=list(dict.fromkeys(k for row in data for k in row))
            with (folder/name).open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=columns); writer.writeheader(); writer.writerows(data)
    columns = [('scenario','场景'),('valid','成功'),('expected','计划'),('failed','失败'),('missing','缺失'),
               ('ttft_ms_p50','可见 TTFT P50 ms'),('ttft_ms_p95','可见 TTFT P95 ms'),
               ('gen_tps_p50','TG TPS P50'),('tpot_ms_p50','TPOT P50 ms'),('e2e_ms_p50','E2E P50 ms'),
               ('peak_used_gib','整机峰值 GiB'),('memory_peak_increase_gib','整机增量 GiB'),
               ('n_gen_tps_valid','速度有效数')]
    def fmt(value):
        return '—' if value is None else f'{value:.3f}' if isinstance(value,float) else str(value)
    def cell(row,key):
        return SCENARIO_LABELS.get(row.get(key),row.get(key)) if key=='scenario' else fmt(row.get(key))
    conditions=[('设备',capture.get('target')),('系统',capture.get('system')),('开始时间',capture.get('started_at')),
                ('引擎 Git HEAD',build.get('git_head')),('模型加载 ms',runtime.get('model_load_ms')),
                ('Prefill 分块',runtime.get('prefill_chunk')),('KV 容量',runtime.get('kv_capacity')),
                ('Embedding 类型',weights.get('embedding_type')),('KV 类型',weights.get('kv_cache_type')),
                ('部署权重文件 GiB',weights.get('total_gib')),('整机基线 GiB',baseline)]
    header='| '+' | '.join(v for _,v in columns)+' |'
    md=[f'# {result["model"]} · CANN 1K 性能基准', '', f'状态：**{STATUS_LABELS[status]}**；范围：{result["scope"]}', '',
        f'输入 1024 token；生成上限 {result["max_tokens"]}；temperature=0；单并发；独立 Context；自然 EOS。', '',
        header, '| '+' | '.join('---' for _ in columns)+' |']
    md += ['| '+' | '.join(cell(row,k) for k,_ in columns)+' |' for row in tables]
    md += ['', '## 部署条件', '', '| 项目 | 值 |', '| --- | --- |']
    md += ['| '+label+' | '+fmt(value).strip()+' |' for label,value in conditions]
    md += ['', '## 测量条件与限制', ''] + ['- '+w for w in warnings]
    md += ['', '原始证据：records.jsonl、aligned.jsonl、memory.jsonl、baseline.json、runtime.json、build.json、capture.json。',
           '图像、视频用例已归档；本次不执行媒体模型。', '']
    (folder/'report.md').write_text('\n'.join(md),encoding='utf-8')
    th=''.join('<th>'+html.escape(v)+'</th>' for _,v in columns)
    tr=''.join('<tr>'+''.join('<td>'+html.escape(cell(row,k))+'</td>' for k,_ in columns)+'</tr>' for row in tables)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CANN 1K benchmark</title><style>body{font-family:system-ui;margin:32px;color:#182b3c;background:#f6f8fa}table{border-collapse:collapse;background:white}th,td{padding:10px;border-bottom:1px solid #dce3e8;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#173f55;color:white}li{margin:8px 0}.table{overflow:auto}</style>'
    page+='<style>.metrics{display:flex;flex-wrap:wrap;gap:16px;margin:24px 0}.metric{background:white;border:1px solid #dce3e8;border-radius:8px;padding:18px 24px;min-width:170px}.metric strong{display:block;font-size:28px;margin-top:8px}.metric span{color:#526b7a;font-size:14px}</style>'
    page+=f'<h1>{html.escape(result["model"])} · CANN 1K 性能基准</h1><p>状态：{STATUS_LABELS[status]} · {len(rows)}/{len(expected)} 条记录 · 输入 1024 token · 生成上限 {result["max_tokens"]} token</p>'
    overall=tables[0]
    ttft=overall['ttft_ms_p50']/1000 if overall['ttft_ms_p50'] is not None else None
    highlights=[('可见 TTFT P50',fmt(ttft)+' 秒'),('生成速度 P50',fmt(overall['gen_tps_p50'])+' token/s'),
                ('整机内存峰值',fmt(overall['peak_used_gib'])+' GiB'),('生成速度有效数',str(overall['n_gen_tps_valid'])+' / '+str(overall['valid']))]
    page+='<div class="metrics">'+''.join('<div class="metric"><span>'+label+'</span><strong>'+value+'</strong></div>' for label,value in highlights)+'</div>'
    page+='<div class="table"><table><thead><tr>'+th+'</tr></thead><tbody>'+tr+'</tbody></table></div><h2>部署条件</h2><ul>'
    page+=''.join('<li>'+label+'：'+html.escape(fmt(value))+'</li>' for label,value in conditions)+'</ul><h2>测量条件与限制</h2><ul>'
    page+=''.join('<li>'+html.escape(w)+'</li>' for w in warnings)+'</ul><p>同目录保留 CSV、JSON 和逐请求原始证据。</p></html>'
    (folder/'report.html').write_text(page,encoding='utf-8')
    return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir',type=Path)
    result=summarize(parser.parse_args().run_dir)
    print(result['status'],result['tables'][0])

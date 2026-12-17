"""Place comparable native 1K runs side by side without mixing measurement scopes."""
import csv
import html
from pathlib import Path
from common import read_json, write_json
from summarize import summarize, STATUS_LABELS


def compare(folders, output):
    folders=[Path(p).resolve() for p in folders]
    if not folders: raise ValueError('At least one run is required')
    data=[]; contract=None
    for folder in folders:
        cases=read_json(folder/'cases.json')
        if cases['scope']=='diagnostic' or 'DIAGNOSTIC' in cases['measurement_boundary']:
            raise ValueError('Diagnostic runs are excluded from performance comparison')
        current=(cases['dataset_sha256'], tuple(sorted(r['id'] for r in cases['cases'])),
                 cases['max_tokens'], cases['temperature'], cases['measurement_boundary'])
        if contract is None: contract=current
        elif contract!=current: raise ValueError('Different samples/protocols cannot share a comparison table')
        result=summarize(folder)
        row=dict(model=result['model'],status=result['status'],run_dir=str(folder),
                 deployed_weight_files_gib=result['deployed_weight_files_gib'],**result['tables'][0])
        data.append(row)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    write_json(output/'comparison.json',data)
    columns=[('model','模型'),('status','状态'),('valid','成功数'),('expected','计划数'),('failed','失败数'),('missing','缺失数'),
             ('ttft_ms_p50','TTFT P50 ms'),('ttft_ms_p95','TTFT P95 ms'),('gen_tps_p50','TG TPS P50'),
             ('tpot_ms_p50','TPOT P50 ms'),('e2e_ms_p50','E2E P50 ms'),('peak_used_gib','整机峰值 GiB'),
             ('memory_peak_increase_gib','整机增量 GiB'),('deployed_weight_files_gib','部署权重 GiB'),
             ('n_gen_tps_valid','速度有效数')]
    with (output/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    def fmt(value):
        if isinstance(value,str) and value in STATUS_LABELS: return STATUS_LABELS[value]
        return '—' if value is None else f'{value:.3f}' if isinstance(value,float) else str(value)
    heading='| '+' | '.join(label for _,label in columns)+' |'
    lines=['# CANN 1K 跨模型性能汇总','',
           f'同一组 1K 用例；原生 C API；单并发；最多生成 {cases["max_tokens"]} token。模型、权重精度及实现不同，结果表示各自部署表现。',
           '性能统计仅基于成功请求；生成速度仅统计可完整观测的解码窗口，失败、缺失及自然 EOS 导致的速度缺失单列。', '',heading,
           '| '+' | '.join('---' for _ in columns)+' |']
    lines+=['| '+' | '.join(fmt(row.get(k)) for k,_ in columns)+' |' for row in data]
    lines+=['','## 原始运行','']+['- '+str(folder) for folder in folders]
    (output/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    table='<table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for _,label in columns)+'</tr>'
    table+=''.join('<tr>'+''.join('<td>'+html.escape(fmt(row.get(k)))+'</td>' for k,_ in columns)+'</tr>' for row in data)+'</table>'
    links=''.join('<li><a href="'+html.escape((folder/'report.html').as_uri(),quote=True)+'">'+html.escape(folder.name)+'</a></li>' for folder in folders)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CANN 1K 汇总</title><style>body{font-family:system-ui;margin:32px;background:#f6f8fa;color:#18364a}table{border-collapse:collapse;background:white}td,th{padding:12px;border-bottom:1px solid #ddd;text-align:right}th{background:#173f55;color:white}.scroll{overflow:auto}</style><h1>CANN 1K 跨模型性能汇总</h1>'
    page+=f'<p>原生 C API · 单并发 · 输入 1024 token · 生成上限 {cases["max_tokens"]} token</p>'
    page+='<p>与交接包 HTTP 结果分栏比较；无有效速度的请求不填零。</p><div class="scroll">'+table+'</div><h2>逐场景及原始结果</h2><ul>'+links+'</ul></html>'
    (output/'comparison.html').write_text(page,encoding='utf-8')
    return data

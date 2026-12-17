"""Collection-level entry point for measured composition and timing evidence."""
import csv
import html
from pathlib import Path
from common import read_json, write_json


def publish(root):
    root = Path(root)
    state = read_json(root/'collection.json') if (root/'collection.json').exists() else read_json(root/'execution.json')
    rows = []
    for run in state['runs']:
        folder = Path(run['run_dir'])
        if not (folder/'reset.json').exists():
            continue
        if not (folder/'memory-composition-summary.json').exists() or not (folder/'timing-breakdown.json').exists():
            continue
        memory = read_json(folder/'memory-composition-summary.json')
        timing = read_json(folder/'timing-breakdown.json')
        with (folder/'samples.csv').open(encoding='utf-8-sig') as stream:
            metric = next(csv.DictReader(stream))
        stages = {s['key']:s['duration_us']/1000 for s in timing['stages']}
        rows.append(dict(case_id=run['case_id'],folder=folder.relative_to(root).as_posix(),status=metric['status'],
            max_tokens=read_json(folder/'cases.json')['max_tokens'],
            input_tokens=int(metric['input_tokens']),completion_tokens=int(metric['completion_tokens']),
            ttft_ms=float(metric['ttft_ms']) if metric['ttft_ms'] else None,
            tpot_ms=float(metric['tpot_ms']) if metric['tpot_ms'] else None,
            tg_tps=float(metric['gen_tps']) if metric['gen_tps'] else None,
            speed_invalid_reason=metric['gen_tps_invalid'],
            load_ms=stages['load'],warmup_ms=stages['warmup'],prefill_ms=stages['prefill'],decode_ms=stages['decode'],
            request_e2e_ms=timing['request_duration_ms'],full_e2e_ms=timing['full_duration_ms'],
            pss_peak_mib=memory['pss_peak_bytes']/1048576 if memory['pss_peak_bytes'] is not None else None,
            npu_new_dma_peak_mib=memory['dma_peak_bytes']/1048576 if memory['dma_peak_bytes'] is not None else None,
            pss_samples=memory['pss_samples'],pss_invalid_samples=memory['pss_invalid_samples'],
            reset_verified=read_json(folder/'reset.json')['safe_to_continue']))
    if not rows:
        return
    expected=len(state['runs'])
    models=' / '.join(dict.fromkeys(run['model'] for run in state['runs']))
    limits=' / '.join(str(v) for v in sorted({r['max_tokens'] for r in rows}))
    inputs=' / '.join(str(v) for v in sorted({r['input_tokens'] for r in rows}))
    result=dict(expected=expected,reported=len(rows),successful=sum(r['status']=='ok' for r in rows),
        failed=sum(r['status']!='ok' for r in rows),cases=rows,
        note='Diagnostic run, independent process and warmup per case. PSS and DMA are separate accounting domains; do not add. Missing stop callback leaves speed null.')
    write_json(root/'detailed-report.json',result)
    with (root/'detailed-report.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    columns=[('case_id','用例'),('status','状态'),('completion_tokens','输出 tokens'),
        ('ttft_ms','TTFT ms'),('tg_tps','TG TPS'),('tpot_ms','TPOT ms'),
        ('prefill_ms','Prefill ms'),('decode_ms','Decode ms'),('request_e2e_ms','请求 E2E ms'),
        ('full_e2e_ms','加载到卸载 ms'),('pss_peak_mib','PSS 峰值 MiB'),('npu_new_dma_peak_mib','新增 DMA 峰值 MiB')]
    esc=lambda v:html.escape(str(v))
    page='''<!doctype html><meta charset="utf-8"><title>Gemma · 8 场景内存与耗时</title>
<style>body{font:15px system-ui;margin:32px;line-height:1.6;color:#25354b}h1{font-size:28px}table{border-collapse:collapse;width:100%}th,td{border:1px solid #d5dce7;padding:10px;text-align:right}th{background:#e9eff7}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}.note{padding:16px;background:#f0f4f8}a{color:#2062a5}.cards{display:flex;gap:20px}.cards div{padding:15px;background:#e8f0f6;border-radius:8px}small{color:#657080}</style>'''
    page=page.replace('<title>Gemma · 8 场景内存与耗时</title>','<title>'+esc(models)+' · 内存与耗时</title>')
    page+='<h1>'+esc(models)+' · '+str(expected)+' 条用例内存与耗时</h1><div class="cards"><div>报告 '+str(len(rows))+' / '+str(expected)+'</div><div>成功 '+str(result['successful'])+'</div><div>失败 '+str(result['failed'])+'</div></div>'
    page+='<p class="note">本次输入长度 '+inputs+' token，最大输出设置 '+limits+' token；每条新建进程、加载模型并预热 8 token。这里是带内存与 host trace 采样的诊断轮次。各用例分别检查资源释放；进程退出不等于 NPU 驱动重置。按原始 smaps 统计的 PSS 与 NPU DMA 分配量分别呈现，不能相加；DMA 权重与 KV 归属含明确标注的推测。</p>'
    if state.get('collection_note'):
        page+='<p class="note">'+esc(state['collection_note'])+'</p>'
    page+='<div class="scroll"><table><tr>'+''.join('<th>'+label+'</th>' for _,label in columns)+'<th>详细结果</th></tr>'
    for row in rows:
        page+='<tr>'
        for key,_ in columns:
            value=row[key]
            value='—' if value is None else f'{value:,.2f}' if isinstance(value,float) else value
            page+='<td>'+esc(value)+'</td>'
        page+='<td><a href="'+row['folder']+'/memory-components.html">成分堆叠图</a>'
        if (root/row['folder']/'dma-peak-composition.json').exists():
            page+='<br><a href="'+row['folder']+'/memory-components.html#dma-peak">DMA 峰值占比饼图</a>'
        page+='<br><a href="'+row['folder']+'/timing-breakdown.html">耗时合并表</a><br><a href="'+row['folder']+'/trace-memory.json">Trace</a></td></tr>'
    page+='</table></div><p>每条结果对应单次请求；重复数不足时，不能据此解释场景间显著差异。速度为 — 时请查看请求报告：例如未观测到停止 token 的回调时间，不能补算可靠 TG TPS / TPOT。PSS 峰值含 runner 和 HiAI 服务的观测份额；DMA 统计本轮新增服务 inode，未归属项可能包含其他客户端。</p>'
    page+='<p><a href="detailed-report.csv">汇总 CSV</a> · <a href="detailed-report.json">汇总 JSON</a> · <a href="index.html">执行与复位记录</a> · <a href="progress.html">采集进度</a></p>'
    (root/'detailed-report.html').write_text(page,encoding='utf-8')
    return result

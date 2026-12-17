"""Read-only device progress and a self-refreshing local dashboard."""
import html
import json
import os
from pathlib import Path
import re
import shlex
import time
from datetime import datetime
from urllib.parse import quote
from common import read_json, write_json


def observe(folder, device):
    folder=Path(folder)
    cases=read_json(folder/'cases.json')
    row=dict(run=folder.name, run_dir=str(folder.resolve()), model=cases['model']['label'], scope=cases['scope'],
             expected=len(cases['cases']), recorded=0, status='等待启动')
    if not (folder/'capture.json').exists(): return row
    capture=read_json(folder/'capture.json')
    remote=shlex.quote(capture['remote'])
    state=device.shell(
        'if test -f '+remote+'/done; then printf "EXIT "; cat '+remote+'/done; fi; '
        'if test -f '+remote+'/records.jsonl; then printf "COUNT "; wc -l <'+remote+'/records.jsonl; '
        'tail -n 1 '+remote+'/records.jsonl; fi')
    count=re.search(r'(?m)^COUNT\s+(\d+)',state)
    done=re.search(r'(?m)^EXIT\s+(\d+)',state)
    row['recorded']=int(count.group(1)) if count else 0
    row['status']='执行请求' if count else '部署 / 加载 / 预热'
    if done:
        row['exit_code']=int(done.group(1))
        row['status']='已完成' if row['exit_code']==0 else '执行失败'
    for line in state.splitlines():
        if line.startswith('{'):
            try: last=json.loads(line)
            except json.JSONDecodeError: continue # A snapshot may overlap an append.
            row['last_id']=last['id']; row['last_status']=last['status']
            if 'start_us' in last:
                row['last_e2e_s']=(last['end_us']-last['start_us'])/1e6
    if not done and row['recorded']<row['expected']:
        row['current_id']=cases['cases'][row['recorded']]['id']
    if capture.get('error'): row['capture_error']=capture['error']
    if (folder/'summary.json').exists():
        total=read_json(folder/'summary.json')['tables'][0]
        if total['recorded']==row['recorded']:
            row['successful']=total['valid']; row['failed']=total['failed']
    return row


def publish(folder, rows, status, error=None):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().astimezone().isoformat(timespec='seconds')
    payload=dict(updated_at=stamp,status=status,runs=rows,error=error)
    write_json(folder/'progress.json',payload)
    esc=lambda value: html.escape(str(value))
    def report_link(target):
        try:
            relative=Path(os.path.relpath(Path(target).resolve(),folder.resolve())).as_posix()
            return quote(relative,safe='/')
        except ValueError: # Windows paths on different drives cannot be relative.
            return Path(target).resolve().as_uri()
    cards=[]
    for row in rows:
        n,total=row.get('recorded',0),row['expected']
        details=[]
        if row.get('current_id'): details.append('当前用例：'+row['current_id'])
        if row.get('last_id'):
            details.append('最近完成：'+row['last_id']+' · '+row.get('last_status',''))
        if row.get('last_e2e_s') is not None:
            details.append(f'最近一条耗时：{row["last_e2e_s"]:.1f} 秒')
        if row.get('capture_error'): details.append(row['capture_error'])
        if 'successful' in row: details.append(f'成功 {row["successful"]} 条 · 失败 {row["failed"]} 条')
        kind={'full_1k':'完整 1K · 80 条','smoke':'8 场景短测','diagnostic':'诊断运行（非正式成绩）'}.get(row['scope'],'自选用例')
        links=[]
        if row.get('run_dir'):
            for name,label in [('report.html','本轮报告'),('samples.csv','逐条 CSV'),('summary.csv','汇总 CSV')]:
                target=Path(row['run_dir'])/name
                if target.is_file():
                    links.append('<a href="'+esc(report_link(target))+'">'+label+'</a>')
        cards.append('<section><div class="top"><h2>'+esc(row['model'])+'</h2><b>'+esc(row['status'])+
                     '</b></div><p>'+kind+' · <strong>'+str(n)+' / '+str(total)+'</strong></p>'+
                     f'<progress max="{total}" value="{n}"></progress>'+
                     ''.join('<p class="detail">'+esc(d)+'</p>' for d in details)+
                     '<small>'+esc(row['run'])+'</small><p>'+(' · '.join(links) if links else '报告将在本轮结束后生成')+'</p></section>')
    page='''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="20"><meta name="viewport" content="width=device-width">
<title>CANN 1K 测试进度</title><style>
body{font-family:system-ui,"Microsoft YaHei",sans-serif;max-width:1050px;margin:36px auto;padding:0 24px;background:#f3f6f9;color:#183449}
header{margin-bottom:24px}.muted,small{color:#607589}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:18px}
section{padding:20px;background:white;border:1px solid #dce4ec;border-radius:12px}.top{display:flex;justify-content:space-between;align-items:center;gap:16px}
h2{font-size:20px;margin:0}b{font-size:14px;color:#096b79}strong{font-size:24px}progress{width:100%;height:16px;accent-color:#087e8b}.detail{font-size:14px;overflow-wrap:anywhere}small{overflow-wrap:anywhere}a{color:#087080}.results{margin-top:24px;line-height:1.8}.button{display:inline-block;background:#087e8b;color:white;border-radius:6px;padding:8px 16px;text-decoration:none}
</style></head><body><header><h1>CANN 1K 测试进度</h1>'''
    page+='<p>'+esc(status)+'</p><p class="muted">每 20 秒自动刷新 · 最近更新 '+esc(stamp)+\
          '</p><p class="muted">完成数按已落盘的整条请求统计；单条 1K 请求可能持续数分钟。若更新时间超过 1 分钟，主机监控可能已停止。</p></header>'
    if error: page+='<p>'+esc(error)+'</p>'
    page+='<div class="grid">'+''.join(cards)+'</div><section class="results"><h2>完成后可以查看</h2>'
    comparison=folder/'comparison/comparison.html'
    if comparison.is_file():
        page+='<p><a class="button" href="'+esc(report_link(comparison))+'">打开所选模型对比报告</a></p>'
    elif any(row['scope']=='diagnostic' for row in rows):
        page+='<p>诊断运行仅保留各模型报告和日志，不生成正式性能对比。</p>'
    elif len(rows)==1:
        page+='<p>本轮结束后，上方会显示报告和 CSV 链接。</p>'
    else: page+='<p>所选模型结束后，这里会显示相同用例与协议的对比报告。</p>'
    page+='<p>TTFT P50/P95 · 生成速度 · TPOT · 整条耗时 · 整机内存峰值/增量 · 部署权重大小 · 成功、失败及缺失数。</p><p>每轮报告包含 8 场景汇总；CSV 可查看逐条指标，原始 JSONL 保留模型回答与 token 时间戳。</p><p class="muted">本轮仅测性能，不计算回答正确率。原生 C API 计时与 HTTP 耗时口径分别标注；短测不作为完整成绩。</p></section></body></html>'
    temporary=folder/'progress.next.html'; temporary.write_text(page,encoding='utf-8')
    temporary.replace(folder/'progress.html')
    return payload

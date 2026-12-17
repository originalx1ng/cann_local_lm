"""Run the authorized two-model suite sequentially and keep a live dashboard."""
import argparse
from pathlib import Path
import subprocess
import sys
import time
from common import ROOT, read_json, write_json
from capture import select_device
from progress import observe, publish
from compare import compare


def run(args):
    out=args.out.resolve()
    if args.resume_monitor and any((out/name).exists() for name in ('qwen-full-1k','gemma-smoke-1k','gemma-full-1k')):
        raise RuntimeError('Monitor-only restart is allowed only while the initial smoke is pending')
    out.mkdir(parents=True,exist_ok=args.resume_monitor)
    device=select_device(args.hdc,args.target)
    specifications=[
        (args.resume_smoke.resolve(),'qwen3.5','smoke'),
        (out/'qwen-full-1k','qwen3.5','full_1k'),
        (out/'gemma-smoke-1k','gemma','smoke'),
        (out/'gemma-full-1k','gemma','full_1k')]
    if args.smoke_only: specifications=[specifications[0],specifications[2]]
    labels={'qwen3.5':'Qwen3.5-0.8B','gemma':'Gemma4 E2B'}
    rows=[dict(run=p.name,model=labels[m],scope=s,expected=80 if s=='full_1k' else 8,
               recorded=0,status='排队等待') for p,m,s in specifications]
    process=None
    try:
        for index,(folder,model,scope) in enumerate(specifications):
            title=f'串行测试：第 {index+1} / {len(rows)} 阶段'
            if index:
                command=[sys.executable,'-X','utf8',str(ROOT/'cli.py'),'run','--model',model,
                         '--out',str(folder),'--reuse-build',str(args.reuse_build.resolve()),
                         '--hdc',str(args.hdc),'--target',device.TARGET,'--timeout',str(args.timeout)]
                command+=['--samples-per-scenario','1' if scope=='smoke' else '10']
                log=(out/f'{folder.name}.log').open('w',encoding='utf-8')
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                write_json(out/'suite.json',dict(pid=process.pid,stage=index,run_dir=str(folder),command=command))
            deadline=time.monotonic()+args.timeout+120
            while True:
                try:
                    if (folder/'cases.json').exists(): rows[index]=observe(folder,device)
                    publish(out,rows,title)
                except (OSError,RuntimeError,ValueError) as error:
                    publish(out,rows,title,'进度读取暂时失败：'+str(error))
                if process and process.poll() is not None:
                    log.close()
                    if process.returncode: raise RuntimeError('Run failed; see '+str(folder))
                    break
                if not process and (folder/'capture.json').exists():
                    capture=read_json(folder/'capture.json')
                    if capture.get('exit_code') is not None and (folder/'summary.json').exists():
                        if capture['exit_code'] or not read_json(folder/'summary.json')['tables'][0]['complete']:
                            raise RuntimeError('Initial smoke failed; see '+str(folder))
                        break
                    if capture.get('error'): raise RuntimeError(capture['error'])
                if time.monotonic()>deadline: raise RuntimeError('Suite wait timed out: '+str(folder))
                time.sleep(20)
            rows[index]=observe(folder,device)
            process=None
        selected=[p for p,m,s in specifications if args.smoke_only or s=='full_1k']
        compare(selected,out/'comparison')
        title='已完成：两模型各 8 条 1K 短测（非 80 条正式成绩）' if args.smoke_only else '已完成：两模型各 80 条完整 1K 测试'
        publish(out,rows,title)
        write_json(out/'suite.json',dict(status='complete',scope='smoke' if args.smoke_only else 'full_1k',comparison=str(out/'comparison/comparison.html')))
        return 0
    except BaseException as error:
        # Failed requests are results too: refresh the comparison instead of
        # leaving an earlier preview (e.g. 2/8) on the dashboard.
        available=[p for p,m,s in specifications if (args.smoke_only or s=='full_1k') and (p/'records.jsonl').exists()]
        try:
            if available: compare(available,out/'comparison')
            for i,(p,m,s) in enumerate(specifications):
                if (p/'capture.json').exists(): rows[i]=observe(p,device)
        except Exception as report_error:
            write_json(out/'report-error.json',dict(error=str(report_error)))
        publish(out,rows,'测试异常结束；已更新可用结果并保留失败记录',str(error))
        write_json(out/'suite.json',dict(status='failed',error=str(error),active_pid=process.pid if process else None))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-smoke',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reuse-build',type=Path,required=True)
    parser.add_argument('--hdc',required=True)
    parser.add_argument('--target')
    parser.add_argument('--timeout',type=int,default=86400)
    parser.add_argument('--resume-monitor',action='store_true',help='Restart only the initial-smoke monitor, before subsequent runs were created')
    parser.add_argument('--smoke-only',action='store_true',help='Only run 8 cases per model and compare the smoke subsets')
    sys.exit(run(parser.parse_args()))

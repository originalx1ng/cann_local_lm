"""Collect live runner/service/kernel evidence during a diagnostic-only batch."""
import argparse
from pathlib import Path
import re
import sys
import threading
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from capture import capture,select_device
from common import read_json
from progress import observe,publish


def run(folder,hdc,target=None,model_dir=None,timeout=7200,on_progress=None):
    folder=Path(folder).resolve(); device=select_device(hdc,target)
    stop=threading.Event()
    label=read_json(folder/'cases.json')['model']['label']
    def update(path,dev):
        if on_progress: on_progress(path,dev)
        else: publish(folder,[observe(folder,dev)],label+' 诊断采集中；不计入正式性能对比')
    services=[]
    for line in device.shell('ps -A').splitlines():
        if re.search(r'\bhiaiserver\b',line): services.append(line.split()[0])
    def collect():
        seen_log=set(); seen_kernel=set()
        with (folder/'system_hilog.txt').open('w',encoding='utf-8') as logs, \
             (folder/'kernel_npu.txt').open('w',encoding='utf-8') as kernel, \
             (folder/'collector.log').open('w',encoding='utf-8') as errors:
            while not stop.is_set():
                try:
                    pids=list(services)
                    if (folder/'capture.json').exists():
                        remote=read_json(folder/'capture.json')['remote']
                        pid=device.shell('cat '+remote+'/runner.pid 2>/dev/null').strip()
                        if pid.isdigit(): pids.append(pid)
                    if pids:
                        for line in device.shell('hilog -x -P '+','.join(pids)).splitlines():
                            if line and line not in seen_log:
                                seen_log.add(line); logs.write(line+'\n')
                        logs.flush()
                    for line in device.shell('dmesg').splitlines():
                        if re.search(r'npu|hiai|nnrt|neural|benchmark-text|out.of.memory|oom-kill',line,re.I) and 'avc: denied' not in line:
                            if line not in seen_kernel:
                                seen_kernel.add(line); kernel.write(line+'\n')
                    kernel.flush()
                except Exception as error:
                    errors.write(str(error)+'\n'); errors.flush()
                stop.wait(2)
    worker=threading.Thread(target=collect,daemon=True); worker.start()
    try:
        result=capture(folder,hdc,target,model_dir=model_dir,timeout=timeout,on_progress=update)
        print(result['status'],result['tables'][0],flush=True)
        return result
    finally:
        stop.set(); worker.join(30)
        try:
            if on_progress: on_progress(folder,device)
            else: publish(folder,[observe(folder,device)],label+' 诊断采集已结束；请查看原始错误码和日志')
        except Exception: pass


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path); parser.add_argument('--hdc',required=True); parser.add_argument('--target')
    parser.add_argument('--model-dir'); parser.add_argument('--timeout',type=int,default=7200)
    args=parser.parse_args(); result=run(args.folder,args.hdc,args.target,args.model_dir,args.timeout)
    sys.exit(0 if result['status'] != 'incomplete' else 1)

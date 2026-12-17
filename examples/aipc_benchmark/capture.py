"""Deploy a uniquely named batch; device-side timing excludes host/HDC transport."""
import importlib.util
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import time
import uuid
from datetime import datetime
from common import ROOT, REPO, read_json, sha256, write_json
from summarize import summarize


def device_module():
    spec=importlib.util.spec_from_file_location('aipc_device', REPO/'examples/x90_models/profiling/device.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def select_device(hdc, target=None):
    device=device_module(); device.HDC=str(hdc)
    if target:
        device.TARGET=target
    else:
        result=subprocess.run([str(hdc),'list','targets'],capture_output=True,check=True,text=True)
        targets=[line.strip() for line in result.stdout.splitlines() if re.fullmatch(r'[A-Za-z0-9_.:-]+',line.strip())]
        if len(targets)!=1: raise RuntimeError('Connect exactly one online X90 device, or pass --target. HDC: '+result.stdout.strip())
        device.TARGET=targets[0]
    if not device.unlocked(): raise RuntimeError('Unlock the device and enable HiShell before running')
    return device


def capture(out, hdc, target=None, model_dir=None, timeout=14400, on_progress=None, memory_components=False):
    out=Path(out).resolve(); cases=read_json(out/'cases.json'); model=cases['model']
    device=select_device(hdc,target)
    model_dir=model_dir or model['device_model_dir']
    if not re.fullmatch(r'/[A-Za-z0-9_./-]+', model_dir) or not re.fullmatch(r'[A-Za-z0-9_.-]+',out.name):
        raise ValueError('Device path/job name must be shell-safe ASCII without spaces')
    root=model_dir if model['model_subdir']=='.' else model_dir+'/'+model['model_subdir']
    remote=model_dir+'/'+out.name+'-'+uuid.uuid4().hex[:8]
    quote=shlex.quote
    required=['prefill/prefill.omc','decode/decode.omc','prefill/weight','decode/weight',model['meta_json'],'tokenizer.json']
    if 'MODEL_READY' not in device.shell(' && '.join('test -r '+quote(root+'/'+p) for p in required)+' && echo MODEL_READY'):
        raise RuntimeError('Device model is incomplete: '+root)
    pins=device.shell('sha256sum '+' '.join(quote(root+'/'+p) for p in ['tokenizer.json',model['meta_json'],'prefill/prefill.omc','decode/decode.omc']))
    if not any(line.split()[0].lower()==cases['tokenizer_sha256'] and line.split()[-1].endswith('/tokenizer.json') for line in pins.splitlines() if len(line.split())==2):
        raise RuntimeError('Host template preparation tokenizer differs from device tokenizer')
    lock='/data/local/tmp/cann-aipc-benchmark.lock'
    if 'LOCKED' not in device.shell('mkdir '+lock+' 2>/dev/null && echo LOCKED'):
        raise RuntimeError('Device benchmark lock is occupied; inspect its owner before resuming: '+lock)
    finished=False
    sampler=None
    info=dict(target=device.TARGET,model=model['id'],remote=remote,expected_requests=len(cases['cases']),
              exit_code=None,device_artifact_hashes=pins,measurement_boundary=cases['measurement_boundary'])
    def save(): write_json(out/'capture.json',info)
    try:
        device.shell('printf %s '+quote(out.name)+' >'+lock+'/owner')
        from inventory import collect
        write_json(out/'weights.json',collect(device,root,model['meta_json']))
        info['system']=device.shell('uname -a')
        info['initial_meminfo']=device.shell('cat /proc/meminfo')
        save()
        build=read_json(out/'build.json')
        if bool(build.get('debug')) != memory_components:
            raise ValueError('Capture memory mode does not match build.json debug flag')
        for name,digest in build['binaries'].items():
            if sha256(out/name)!=digest: raise ValueError('Binary changed after signing: '+name)
        with tarfile.open(out/'binaries.tar','w') as archive:
            for name in build['binaries']: archive.add(out/name,arcname=name)
        shutil.copyfile(ROOT/'run_device.sh',out/'run_device.sh')
        if 'CREATED' not in device.shell('mkdir '+quote(remote)+' && echo CREATED'):
            raise RuntimeError('Device run directory already exists: '+remote)
        with tempfile.TemporaryDirectory(prefix='cann-aipc-') as tmp:
            for name in ('binaries.tar','cases.json','run_device.sh'):
                shutil.copyfile(out/name,Path(tmp)/name)
                device.hdc('file','send',name,remote+'/',cwd=tmp)
        shell_remote=remote.replace('/storage/media/100/local/files/Docs/','/storage/Users/currentUser/',1)
        command='sh '+shell_remote+'/run_device.sh '+model['model_subdir']
        if memory_components:
            from memory_components import DriverSampler
            sampler=DriverSampler(out,device,remote,timeout)
            sampler.start()
            command+=' memory'
            info['memory_components']=True
        info['command']=command
        device.shell('power-shell timeout -o '+str(int((timeout+120)*1000)))
        info['window_id']=device.launch(command)
        info['started_at']=datetime.now().astimezone().isoformat(timespec='seconds')
        save()
        if not info['window_id']: raise RuntimeError('Could not open a fresh HiShell window; close unused windows and retry')
        deadline=time.monotonic()+timeout; previous=-1
        while time.monotonic()<deadline:
            if on_progress: on_progress(out,device)
            state=device.shell('if test -f '+remote+'/done; then echo DONE; cat '+remote+'/done; '
                               'elif test -f '+remote+'/records.jsonl; then wc -l <'+remote+'/records.jsonl; fi').strip()
            completed=re.fullmatch(r'DONE\s+(\d+)',state)
            if completed:
                info['exit_code']=int(completed.group(1)); finished=True; break
            if state.isdigit() and int(state)!=previous:
                previous=int(state); print(f'{model["label"]}: {previous}/{len(cases["cases"])} records',flush=True)
            time.sleep(5)
        if not finished:
            raise RuntimeError('Run timed out. Evidence and device lock retained; inspect '+remote)
    except BaseException as error:
        info['error']=str(error); save()
        raise
    finally:
        # Retrieve partial evidence too. Never remove raw evidence or kill unrelated jobs.
        if sampler:
            try: sampler.finish(finished, bool(info.get('window_id')))
            except Exception as error: info['sampler_error']=str(error)
        try:
            with tempfile.TemporaryDirectory(prefix='cann-aipc-results-') as tmp:
                for line in device.shell('ls '+quote(remote)+' 2>/dev/null').splitlines():
                    name=line.strip()
                    if re.fullmatch(r'[A-Za-z0-9_.-]+',name) and (name.endswith(('.json','.jsonl','.stdout','.stderr','.pid','.csv','.raw','.txt','.done')) or name=='done'):
                        if name=='cases.json': continue
                        received = subprocess.run([device.HDC, '-t', device.TARGET, 'file', 'recv',
                            remote+'/'+name, name], cwd=tmp, capture_output=True, timeout=180)
                        receipt = (received.stdout+received.stderr).decode('utf-8', errors='replace')
                        if received.returncode or re.search(r'(?im)^\s*\[(?:Fail|Error)\]', receipt):
                            raise RuntimeError('Evidence retrieval failed for '+name+': '+receipt)
                        shutil.copyfile(Path(tmp)/name,out/name)
        except Exception as error:
            info['retrieval_error']=str(error)
        if info.get('exit_code') not in (None,0) and (out/'runner.pid').exists():
            try:
                pid=(out/'runner.pid').read_text().strip()
                if pid.isdigit():
                    (out/'hilog.txt').write_text(device.shell('hilog -x -P '+pid),encoding='utf-8')
            except Exception as error: info['hilog_error']=str(error)
        if finished or not info.get('window_id'):
            device.shell('rm -f '+lock+'/owner && rmdir '+lock)
        try: device.shell('power-shell timeout -r')
        except Exception as error: info['power_restore_error']=str(error)
        save()
        if (out/'records.jsonl').exists(): summarize(out)
        if on_progress: on_progress(out,device)
    return summarize(out)

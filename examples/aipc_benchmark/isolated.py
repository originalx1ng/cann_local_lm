"""One request per native process, with auditable teardown before the next request."""
from datetime import datetime
import html
from pathlib import Path
import re
import time
import uuid
from common import ROOT, profile, read_json, write_json
from build import build, reuse_build, tools_config
from prepare_cases import prepare
from capture import capture, select_device
from progress import observe, publish


def reset_check(folder, device, memory=None):
    captured = read_json(folder/'capture.json')
    pid_file = folder/'runner.pid'
    pid = pid_file.read_text().strip() if pid_file.exists() else ''
    if captured.get('exit_code') is None or not pid.isdigit():
        raise RuntimeError('Cannot verify process completion; retain lock/evidence and stop')
    state = device.shell(f'if test -d /proc/{pid}; then echo PID_PRESENT; else echo PID_GONE; fi')
    result = dict(strategy='process', pid=int(pid), process_gone='PID_GONE' in state,
                  system_meminfo_after=device.shell('cat /proc/meminfo'),
                  uptime_after=device.shell('cat /proc/uptime'),
                  note='Fresh process/model/warmup for next case; does not reset the NPU driver or flush system file cache.')
    result['safe_to_continue'] = result['process_gone']
    if memory is not None:
        driver = memory['driver']
        result['driver'] = {key: driver[key] for key in ('lifecycle_observable',
            'named_model_buffers_after', 'new_service_buffers_after')}
        # HiAI serves other clients too. Preserve its residual allocations, but do
        # not claim every new global buffer belongs to this benchmark. Large
        # anonymous buffers remain an attribution ambiguity and block continuation.
        ambiguous = [b for b in driver['new_service_buffers_after']
                     if b.get('name') == 'NULL' and b['bytes'] > 200_000_000]
        live = memory.get('ledger', {}).get('live_at_exit', [])
        result['driver']['ambiguous_large_buffers_after'] = ambiguous
        result['driver']['ledger_live_allocations_at_exit'] = live
        result['driver']['full_service_baseline_restored'] = not driver['new_service_buffers_after']
        result['safe_to_continue'] &= driver['lifecycle_observable'] and not driver['named_model_buffers_after'] and not ambiguous and not live
        result['reset_boundary'] = 'Process exited; exposed allocation ledger empty; named model DMA released; no new anonymous service buffer >200 MB remains. Other global service state is not reset or attributed.'
    # Close only our completed window, and only if it is still focused.
    result['window_closed'] = False
    if result['process_gone'] and captured.get('window_id'):
        try:
            focus, windows, _ = device.windows()
            if focus == captured['window_id'] and focus in windows and device.unlocked():
                device.shell('uitest uiInput keyEvent 2045 2093')
                time.sleep(.5)
                result['window_closed'] = captured['window_id'] not in device.windows()[1]
        except Exception as error:
            result['window_cleanup_error'] = str(error)
    write_json(folder/'reset.json', result)
    return result


def report_collection(out, rows, plan, status, error=None):
    write_json(out/'execution.json', dict(status=status, mode=plan['mode'], runs=rows, error=error))
    publish(out, rows, status, error)
    esc = lambda x: html.escape(str(x))
    body = ''
    for row in rows:
        folder = Path(row['run_dir'])
        links = []
        for name, label in [('report.html', '请求指标'), ('memory-components.html', '内存分项'),
                            ('timing-breakdown.html', '分阶段耗时'),
                            ('trace-memory.json', 'Trace'), ('reset.json', '复位检查')]:
            if (folder/name).exists():
                links.append(f'<a href="{esc(folder.name)}/{name}">{label}</a>')
        body += '<tr><td>'+esc(row['model'])+'</td><td>'+esc(row['case_id'])+'</td><td>'+esc(row['status'])+'</td><td>'+' · '.join(links)+'</td></tr>'
    page = '<!doctype html><meta charset="utf-8"><title>Gemma / AIPC 独立进程采集</title><style>body{font:16px system-ui;margin:40px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:12px}</style>'
    page += '<h1>逐条独立进程采集</h1><p>'+esc(status)+'</p><p>每条重新加载模型和预热；内存诊断值含采样开销。不同内存口径不可相加。不会合并成一次连续批次成绩。</p>'
    if error:
        page += '<p>'+esc(error)+'</p>'
    page += '<table><tr><th>模型</th><th>用例</th><th>状态</th><th>结果</th></tr>'+body+'</table><p><a href="progress.html">实时进度</a></p>'
    if (out/'components-overview.html').exists():
        page += '<p><a href="components-overview.html">全部用例的内存分项对照</a></p>'
    if (out/'detailed-report.html').exists():
        page += '<p><a href="detailed-report.html">PSS / NPU 堆叠图与端到端耗时汇总</a></p>'
    if (out/'recovery-summary.html').exists():
        page += '<p><a href="recovery-summary.html">原始失败与设备重启复测</a></p>'
    (out/'index.html').write_text(page, encoding='utf-8')


def summarize_isolated(out):
    from memory_components import export, csv_rows, write_csv
    out = Path(out).resolve()
    combined = (out/'collection.json').exists()
    plan = read_json(out/'plan.json')
    state = read_json(out/('collection.json' if combined else 'execution.json'))
    data = []
    for row in state['runs']:
        folder = Path(row['run_dir'])
        # A completed reset is the publication boundary: never race live capture.
        if not (folder/'reset.json').exists():
            continue
        memory = export(folder) if plan['memory_components'] else None
        samples = csv_rows(folder/'samples.csv')
        sample = samples[0] if len(samples) == 1 else {}
        values = dict(case_id=row['case_id'], status=sample.get('status', 'missing'),
                      e2e_ms=sample.get('e2e_ms'), ttft_ms=sample.get('ttft_ms'),
                      completion_tokens=sample.get('completion_tokens'),
                      reset_verified=read_json(folder/'reset.json')['safe_to_continue'])
        if memory:
            values.update(kv_peak_bytes=memory['ledger']['category_peak_bytes'].get('kv.buffer'),
                          runtime_tensor_peak_bytes=memory['ledger']['category_peak_bytes'].get('tensor.buffer'),
                          kv_request_peak_bytes=memory['request_allocation_peak_bytes'].get(row['case_id'], {}).get('kv.buffer'))
            values.update(memory['driver']['peak_bytes'])
        data.append(values)
    if data:
        write_csv(out/'components-overview.csv', data, list(data[0]))
    write_json(out/'components-overview.json', dict(cases=data, expected=plan['total_requests'],
        complete=len(data) == plan['total_requests'] and all(r['status'] == 'ok' and r['reset_verified'] for r in data),
        note='Independent processes; diagnostic timings. Memory columns have different scopes and must not be summed.'))
    columns = [('case_id', '用例'), ('status', '状态'), ('e2e_ms', 'E2E ms'),
               ('kv_peak_bytes', 'KV 生命周期峰值 MiB'), ('kv_request_peak_bytes', 'KV 请求峰值 MiB'), ('runtime_tensor_peak_bytes', 'Runtime 张量 MiB'),
               ('prefill_feature_map_bytes', 'Prefill FM MiB'), ('decode_feature_map_bytes', 'Decode FM MiB'),
               ('inferred_weight_candidate_bytes', '权重候选 MiB（推测）'), ('process_pss_bytes', 'PSS MiB')]
    cell = lambda r, key: html.escape(str(r.get(key, '未知'))) if not key.endswith('_bytes') else ('未知' if r.get(key) is None else f'{r[key]/1048576:.2f}')
    page = '<!doctype html><meta charset="utf-8"><title>内存分项对照</title><style>body{font:15px system-ui;margin:32px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:10px}</style><h1>内存分项对照</h1><p>每条独立进程；各列口径不同，不可求和。权重仅为候选分配量；内部 workspace 未知。诊断采样不作为正式性能成绩。</p><table><tr>'
    page += ''.join('<th>'+label+'</th>' for _, label in columns)+'</tr>'
    page += ''.join('<tr>'+''.join('<td>'+cell(row, key)+'</td>' for key, _ in columns)+'</tr>' for row in data)
    page += '</table><p><a href="index.html">逐条 trace / 内存图 / 复位检查</a> · <a href="components-overview.csv">CSV</a></p>'
    (out/'components-overview.html').write_text(page, encoding='utf-8')
    from detailed_report import publish as publish_detailed
    publish_detailed(out)
    if not combined:
        report_collection(out, state['runs'], plan, state['status'], state.get('error'))
    return data


def run_isolated(args, plan):
    out = (args.out or ROOT/'output'/f'isolated-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}').resolve()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', out.name):
        raise ValueError('Output folder name must be shell-safe ASCII')
    out.mkdir(parents=True, exist_ok=False)
    print('RESULTS', out, flush=True)
    write_json(out/'plan.json', plan)
    rows, folders = [], []
    for model in plan['models']:
        for case in plan['cases']:
            folder = out/(model+'-'+case['id'])
            folder.mkdir()
            data = prepare(model, folder/'cases.json', args.hf_dir, case_ids=[case['id']],
                           length=args.length, max_tokens=args.max_tokens)
            data['measurement_boundary'] += '; fresh process/model/warmup per selected case'
            if args.memory_components:
                data['scope'] = 'diagnostic'
                data['measurement_boundary'] += '; DIAGNOSTIC debug allocation ledger + host trace + PSS/DMA sampling'
            write_json(folder/'cases.json', data)
            folders.append(folder)
            rows.append(dict(run=folder.name, run_dir=str(folder), model=profile(model)['label'],
                case_id=case['id'], scope=data['scope'], expected=1, recorded=0, status='排队等待'))
    save = lambda status, error=None: report_collection(out, rows, plan, status, error)
    save('用例已准备')
    if args.command == 'prepare':
        return 0
    reuse, active, failure = args.reuse_build, 0, False
    try:
        config = tools_config(args.sdk, args.java, args.signer, args.hdc)
        for active, folder in enumerate(folders):
            rows[active]['status'] = '构建 / 签名'
            save('正在构建')
            if reuse:
                reuse_build(reuse, folder, debug=args.memory_components)
            else:
                build(folder, config, debug=args.memory_components)
            reuse = folder
            if args.command == 'build':
                rows[active]['status'] = '构建完成，尚未执行'
                continue
            device = select_device(config['hdc'], args.target)
            # Refuse to overlap a benchmark started outside the shared AIPC lock.
            processes = device.shell('ps -A')
            if re.search(r'\b(?:benchmark-text|profile-dialogue)\b', processes):
                raise RuntimeError('An inference benchmark is already running; inspect it before retrying')
            (folder/'kernel-before.txt').write_text(device.shell('dmesg'), encoding='utf-8')
            def update(path, dev):
                observed = observe(path, dev)
                rows[active].update(observed)
                save(f'串行采集 {active+1}/{len(folders)}')
            result = capture(folder, config['hdc'], args.target, args.model_dir,
                             timeout=args.timeout, on_progress=update, memory_components=args.memory_components)
            (folder/'kernel-after.txt').write_text(device.shell('dmesg'), encoding='utf-8')
            memory = None
            if args.memory_components:
                from memory_components import export
                memory = export(folder)
            reset = reset_check(folder, device, memory)
            total = result['tables'][0]
            good = result['status'] != 'incomplete'
            rows[active].update(recorded=total['recorded'], successful=total['valid'], failed=total['failed'],
                status='完成，已检查进程退出' if good else '请求失败，已检查进程退出', reset=reset)
            save(f'完成 {active+1}/{len(folders)}')
            print(rows[active]['status'], rows[active]['case_id'], flush=True)
            if not reset['safe_to_continue']:
                raise RuntimeError('Reset could not be verified: process or new model/service DMA buffers remain. Stop before next case; inspect reset.json. A target reboot may be needed.')
            if not good:
                failure = True
                if not args.keep_going:
                    for row in rows[active+1:]:
                        row['status'] = '未执行：前序失败'
                    break
        save('构建完成' if args.command == 'build' else '采集结束，存在失败' if failure else '采集完成')
        if args.command == 'run':
            summarize_isolated(out)
        return int(failure)
    except BaseException as error:
        rows[active]['status'] = '异常，已停止后续运行'
        for row in rows[active+1:]:
            row['status'] = '未执行：前序异常'
        save('停止并保留证据', str(error))
        raise

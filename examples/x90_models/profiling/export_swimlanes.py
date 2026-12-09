"""Export measured spans plus explicitly labelled overview lanes to Perfetto JSON.

Only the standard library is required. Original event CSV files are not changed.
PID/TID values in the output are viewer IDs, not operating-system IDs.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def thread_role(names):
    if 'scheduler.step' in names:
        return 3, 'Inference worker: prefill / decode / sampling'
    if 'load.pipeline' in names or 'request.submit' in names:
        return 0, 'Main: model load / context / request submit'
    if 'load.tokenizer' in names:
        return 1, 'Async loader: tokenizer'
    if 'load.token_identity' in names:
        return 2, 'Async loader: token identity'
    return 4, 'Other host thread'


def export(root, mode, context=None):
    source = read_csv(root / f'{mode}-events.csv')
    if any(e['name'] == 'trace.dropped' for e in source):
        raise ValueError('Trace contains dropped events; refusing an incomplete export')
    requests = read_csv(root / f'{mode}-metrics.csv')
    tokens = read_csv(root / f'{mode}-tokens.csv')
    if context is not None:
        requests = [r for r in requests if int(r['context']) == context]
        source = [e for e in source if int(e['context']) == context]
        selected = {(r['case'], r['repeat']) for r in requests}
        tokens = [t for t in tokens if (t['case'], t['repeat']) in selected]
    if not source or not requests:
        raise ValueError(f'No trace data for {mode}, context={context}')
    origin = min([int(e['start_us']) for e in source] + [int(r['start_us']) for r in requests])
    names = defaultdict(set)
    for e in source:
        names[e['thread']].add(e['name'])
    hashes = sorted(names, key=lambda t: (thread_role(names[t])[0], t))
    tids = {t: i + 1 for i, t in enumerate(hashes)}
    trace = []

    def metadata(pid, name, tid=None, order=0):
        key = 'process' if tid is None else 'thread'
        identity = {'pid': pid}
        if tid is not None:
            identity['tid'] = tid
        trace.append({'ph': 'M', 'name': key + '_name', **identity, 'args': {'name': name}})
        trace.append({'ph': 'M', 'name': key + '_sort_index', **identity, 'args': {'sort_index': order}})

    label = 'Model'
    for filename in ('model-profile.json', 'capture.json'):
        if (root / filename).is_file():
            info = json.loads((root / filename).read_text(encoding='utf-8'))
            label = info.get('label', info.get('model', label))
            if label != 'Model':
                break
    metadata(1, f'{label} {mode} | measured host threads', order=1)
    metadata(2, 'Overview | derived lanes, NOT OS threads or NPU queues', order=0)
    for t in hashes:
        metadata(1, thread_role(names[t])[1], tids[t], tids[t])
    for tid, name in enumerate(['Requests', 'TTFT: request to first token', 'Prefill chunks',
                                'Decode forward steps', 'Backend RunSync (host wall time)',
                                'CPU sampling', 'Token callbacks'], 1):
        metadata(2, name, tid, tid)

    def span(pid, tid, name, phase, start, duration, args):
        start, duration = int(start), int(duration)
        if start < origin or duration < 0:
            raise ValueError(f'Invalid span: {name}')
        trace.append({'ph': 'X', 'pid': pid, 'tid': tid, 'name': name, 'cat': phase,
                      'ts': start - origin, 'dur': duration, 'args': args})

    by_context = defaultdict(list)
    for r in requests:
        by_context[int(r['context'])].append(r)
    for e in source:
        ctx, step = int(e['context']), int(e['step'])
        args = {'context': ctx, 'step': step, 'count': int(e['count']),
                'original_thread_hash': e['thread'], 'source': 'measured host span'}
        matches = [r for r in by_context[ctx]
                   if int(r.get('prepare_start_us', r['start_us'])) <= int(e['start_us']) <= int(r['end_us'])]
        if len(matches) == 1:
            r = matches[0]
            args.update(case=r['case'], repeat=int(r['repeat']), request_status=int(r['status']))
        span(1, tids[e['thread']], e['name'], e['phase'], e['start_us'], e['duration_us'], args)
        lane = None
        if e['name'] == 'scheduler.step':
            lane = {'prefill': 3, 'decode': 4}.get(e['phase'])
        elif e['name'] == 'backend.run_sync':
            lane = 5
        elif e['name'] == 'sample.total':
            lane = 6
        if lane is not None:
            span(2, lane, f"{e['phase']} ctx={ctx} step={step}", 'overview',
                 e['start_us'], e['duration_us'], {**args, 'source': 'copy of measured span; do not sum twice'})

    for r in requests:
        status = int(r['status'])
        label = f"{r['case']} repeat={r['repeat']} ctx={r['context']}" + (' FAILED' if status else '')
        args = {k: int(v) if k != 'case' else v for k, v in r.items()}
        args['source'] = 'derived from measured request/callback timestamps'
        span(2, 1, label, 'request', r['start_us'], int(r['end_us']) - int(r['start_us']), args)
        if int(r['ttft_us']) >= 0:
            span(2, 2, 'TTFT ' + label, 'ttft', r['start_us'], r['ttft_us'], args)
        if status:
            trace.append({'ph': 'I', 's': 't', 'pid': 2, 'tid': 1, 'name': 'Request failed',
                          'cat': 'failure', 'ts': int(r['end_us']) - origin, 'args': args})
    request_keys = {(r['case'], r['repeat']): r for r in requests}
    for t in tokens:
        r = request_keys[t['case'], t['repeat']]
        trace.append({'ph': 'I', 's': 't', 'pid': 2, 'tid': 7,
                      'name': f"token {t['index']} ctx={r['context']}", 'cat': 'token',
                      'ts': int(t['timestamp_us']) - origin,
                      'args': {'context': int(r['context']), 'token_id': int(t['token_id']),
                               'index': int(t['index']), 'interval_ms': int(t['interval_us']) / 1000,
                               'interval_kind': 'TTFT' if int(t['index']) == 0 else 'ITL'}})
    # RAII spans are recorded on exit. Sort enclosing spans first when starts tie.
    trace.sort(key=lambda e: (0 if e['ph'] == 'M' else 1, e.get('ts', 0),
                              -e.get('dur', 0), e['pid'], e.get('tid', 0)))
    artifact = {'traceEvents': trace, 'displayTimeUnit': 'ms',
                'otherData': {'mode': mode, 'context_filter': context,
                              'clock': 'steady_clock; source timestamps in microseconds',
                              'origin_us': origin, 'host_spans': len(source),
                              'note': 'Overview lanes duplicate measured spans. No kernel scheduling or NPU operator trace.'}}
    suffix = f'-ctx{context}' if context is not None else ''
    path = root / f'{mode}{suffix}-swimlanes.json'
    path.write_text(json.dumps(artifact, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results', type=Path)
    ap.add_argument('--mode', choices=['baseline', 'greedy'], default='baseline')
    ap.add_argument('--context', type=int, help='Export only one request, omitting shared startup')
    options = ap.parse_args()
    print(export(options.results, options.mode, options.context))

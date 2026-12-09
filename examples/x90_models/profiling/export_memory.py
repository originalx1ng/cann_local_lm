"""Export opt-in memory ledger as Perfetto counters alongside timing swimlanes."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from export_swimlanes import export as export_swimlanes


def union_size(ranges):
    total = 0
    edge = -1
    for start, size in sorted(ranges):
        end = start + size
        total += max(0, end - max(edge, start))
        edge = max(edge, end)
    return total


def export(root, mode='memory'):
    with (root / f'{mode}-memory.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r['category'] == 'trace.dropped' for r in rows):
        raise ValueError('Empty or incomplete memory ledger')
    for row in rows:
        for key in ('sequence', 'time_us', 'context', 'step', 'object', 'bytes'):
            row[key] = int(row[key])
    assert [r['sequence'] for r in rows] == list(range(len(rows)))
    assert all(b['time_us'] >= a['time_us'] for a, b in zip(rows, rows[1:]))
    path = export_swimlanes(root, mode)
    trace = json.loads(path.read_text(encoding='utf-8'))
    previous_origin = trace['otherData']['origin_us']
    origin = min(previous_origin, rows[0]['time_us'])
    for e in trace['traceEvents']:
        if 'ts' in e:
            e['ts'] += previous_origin - origin
    events = trace['traceEvents']
    events.append({'ph': 'M', 'pid': 3, 'name': 'process_name',
                   'args': {'name': 'Memory | exposed buffers / mappings / process RSS; NOT additive'}})
    live, current, peaks = {}, Counter(), Counter()
    allocations, unknown, artifacts = [], [], []
    ranges = defaultdict(list)
    process_peaks = Counter()
    freed = 0
    untracked_frees = 0

    def counter(name, r, value):
        events.append({'ph': 'C', 'pid': 3, 'tid': 1, 'name': name,
                       'ts': r['time_us'] - origin, 'args': {'MiB': value / 1048576}})

    for r in rows:
        action, category, obj = r['action'], r['category'], r['object']
        args = {k: r[k] for k in ('phase', 'context', 'step', 'category', 'object', 'bytes', 'detail')}
        if action == 'alloc':
            if obj in live:
                raise ValueError(f'Duplicate live object: {obj}')
            live[obj] = r
            current[category] += r['bytes']
            peaks[category] = max(peaks[category], current[category])
            counter(category + ' | live exposed bytes', r, current[category])
            allocations.append(dict(r))
        elif action == 'free':
            alloc = live.pop(obj, None)
            if alloc is None:
                untracked_frees += 1
            else:
                category = alloc['category']
                current[category] -= alloc['bytes']
                assert current[category] >= 0
                counter(category + ' | live exposed bytes', r, current[category])
                freed += 1
        elif action == 'counter':
            process_peaks[category] = max(process_peaks[category], r['bytes'])
            counter(category, r, r['bytes'])
        elif action == 'weight_ref':
            ranges[r['phase']].append((obj, r['bytes']))
        elif action == 'artifact':
            artifacts.append(r)
        elif action == 'unknown':
            unknown.append(r)
        events.append({'ph': 'I', 's': 't', 'pid': 3, 'tid': 2, 'name': f'{action}: {r["category"]}',
                       'ts': r['time_us'] - origin, 'args': args})
    events.sort(key=lambda e: (0 if e['ph'] == 'M' else 1, e.get('ts', 0), -e.get('dur', 0)))
    trace['otherData'].update(origin_us=origin, memory_events=len(rows),
                             memory_note='Tensor GetSize and mmap lengths are not residency. Workspace unknown is not zero.')
    trace_path = root / f'{mode}-with-memory.json'
    trace_path.write_text(json.dumps(trace, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    with (root / f'{mode}-allocations.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(allocations)
    kv_context = Counter()
    for r in allocations:
        if r['category'] == 'kv.buffer': kv_context[r['context']] += r['bytes']
    summary = {'memory_events': len(rows), 'allocation_events': len(allocations), 'matched_frees': freed,
               'untracked_frees': untracked_frees, 'live_at_exit': list(live.values()),
               'category_peak_exposed_bytes': dict(peaks), 'kv_allocated_bytes_by_context': dict(kv_context),
               'process_peak_sampled_bytes': dict(process_peaks), 'compiled_weight_file_payloads': artifacts,
               'queried_weight_virtual_range_union_bytes_by_phase': {k: union_size(v) for k, v in ranges.items()},
               'weight_query_coverage': [r for r in rows if r['category'] == 'weights.query_coverage'],
               'unknown': unknown,
               'limitations': ['Do not add mapped lengths, file payloads, exposed buffers and RSS together.',
                               'Virtual-range union cannot prove physical deduplication across different virtual mappings.',
                               'Whole-graph internal workspace is not exposed by this instrumentation.',
                               'Memory diagnostics change timing; this capture is not a performance A/B.']}
    (root / f'{mode}-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('unknown', 'compiled_weight_file_payloads',
                                                                  'live_at_exit', 'weight_query_coverage')}, indent=2))
    print('TRACE', trace_path)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--mode', default='memory')
    args = parser.parse_args()
    export(args.results, args.mode)

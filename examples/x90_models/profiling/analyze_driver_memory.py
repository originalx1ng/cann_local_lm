"""Summarize named model DMA-BUFs; keep unattributed service allocations separate."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def parse_dma(text):
    result = {}
    for line in text.splitlines():
        fields = [v.strip() for v in line.split('\t')]
        if len(fields) >= 9 and fields[0].isdigit():
            inode = int(fields[5])
            result[inode] = {'inode': inode, 'bytes': int(fields[0]), 'name': fields[6],
                             'exporter_pid': int(fields[7]), 'exporter_task': fields[8]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    args = parser.parse_args()
    root = args.results
    before = parse_dma((root / 'dma_before.txt').read_text(encoding='utf-8'))
    after = parse_dma((root / 'dma_after.txt').read_text(encoding='utf-8'))
    seen, samples = {}, []
    for f in sorted((root / 'driver-samples').glob('*.json')):
        raw = json.loads(f.read_text(encoding='utf-8'))
        dma = parse_dma(raw['dma_buf'])
        row = {'sample': f.name, 'device_uptime_s': float(raw['uptime'].split()[0]),
               'prefill_named_fm_bytes': 0, 'decode_named_fm_bytes': 0}
        for inode, b in dma.items():
            phase = next((p for p in ['prefill', 'decode']
                          if b['name'] == f'e2e/{p}/{p}.omc:[fm]'), None)
            if phase:
                row[phase + '_named_fm_bytes'] += b['bytes']
            if inode not in seen:
                seen[inode] = dict(b, first_sample=f.name, last_sample=f.name,
                                  existed_before=inode in before, remains_after=inode in after)
            else:
                seen[inode]['last_sample'] = f.name
        samples.append(row)
    named = [b for b in seen.values() if b['name'].startswith('e2e/') and b['name'].endswith(':[fm]')]
    # An inference, not an authoritative tag: match large anonymous hiaiserver
    # buffers which appeared during this run and disappeared on model unload.
    weight_candidates = [b for b in seen.values() if b['name'] == 'NULL' and
                         b['exporter_task'] == 'hiaiserver' and b['bytes'] > 200_000_000 and
                         not b['existed_before'] and not b['remains_after']]
    candidates = {b['inode'] for b in weight_candidates}
    candidate_peak = 0
    for f, row in zip(sorted((root / 'driver-samples').glob('*.json')), samples):
        raw = json.loads(f.read_text(encoding='utf-8'))
        dma = parse_dma(raw['dma_buf'])
        row['inferred_weight_candidate_bytes'] = sum(b['bytes'] for i, b in dma.items() if i in candidates)
        candidate_peak = max(candidate_peak, row['inferred_weight_candidate_bytes'])
    with (root / 'driver-memory-samples.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(samples[0]))
        w.writeheader(); w.writerows(samples)
    summary = {'named_feature_map_buffers': named,
               'named_feature_map_peak_bytes': {p: max(r[p + '_named_fm_bytes'] for r in samples)
                                                for p in ['prefill', 'decode']},
               'inferred_weight_candidates': weight_candidates,
               'inferred_weight_candidate_peak_bytes': candidate_peak,
               'other_named_hiaiserver_buffers': [b for b in seen.values() if b['exporter_task'] == 'hiaiserver'
                                                and b['name'] != 'NULL' and b not in named],
               'limitations': ['[fm] is a driver feature-map allocation, not a measurement of all operator scratch peaks.',
                               'Anonymous weight attribution is inferred from size and lifecycle, not returned by a weight API.',
                               'Global hiaiserver totals include other clients. Unknown/default_test buffers are excluded.',
                               'DMA-BUF sizes are allocation extents, not RSS/PSS. Snapshots can miss short-lived allocations.',
                               'Snapshot time is /proc/uptime sampled before sequential reads, not precise host-span alignment.']}
    (root / 'driver-memory-summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'other_named_hiaiserver_buffers'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

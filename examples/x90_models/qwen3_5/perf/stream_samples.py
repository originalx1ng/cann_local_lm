"""Decode the historical procfs sampling format."""
import json


def unpack_stream(source, destination):
    """Decode framed procfs reads without modifying their contents."""
    raw, fields, current = None, {}, None
    count = 0
    def flush():
        nonlocal count
        if raw is None:
            return
        if 'end' not in raw:
            raise ValueError('Incomplete stream sample')
        raw.update({k: ''.join(v) for k, v in fields.items()})
        raw['uptime'] = str(raw['begin'])
        (destination / f'{count:04d}.json').write_text(json.dumps(raw), encoding='utf-8')
        count += 1
    with source.open(encoding='utf-8', errors='replace') as stream:
        for line in stream:
            if line.startswith('@@SAMPLE\t'):
                flush()
                _, index, begin, pid = line.strip().split('\t')
                if int(index) != count:
                    raise ValueError('Sample sequence gap')
                raw, fields, current = dict(begin=float(begin), pid=int(pid), timestamp_resolution_s=.01), {}, None
            elif line.startswith('@@DMA\t'):
                raw['dma_begin'] = float(line.strip().split('\t')[1])
                current = 'dma_buf'; fields[current] = []
            elif line.startswith('@@END\t'):
                raw['end'] = float(line.strip().split('\t')[1]); current = None
            elif line.strip() in ('@@PSS', '@@SMAPS'):
                current = 'smaps_rollup' if line.strip() == '@@PSS' else 'smaps'
                fields[current] = []
            elif current:
                fields[current].append(line)
            elif line.strip():
                raise ValueError('Unexpected content outside sample framing')
    flush()
    return count

"""Select immutable source cases without loading a model or contacting a device."""
from collections import Counter
from pathlib import Path
from common import ROOT, read_jsonl
from verify_package import verify

LENGTHS = {'1k': 1024, '4k': 4096, '32k': 32768}


def words(values):
    return list(dict.fromkeys(part.strip() for value in (values or [])
                             for part in value.split(',') if part.strip()))


def select_cases(length='1k', scenarios=None, datasets=None, case_ids=None,
                 samples_per_scenario=None, offset=0):
    verify()
    if length not in LENGTHS:
        raise ValueError('Unknown input length: ' + str(length))
    if offset < 0 or (samples_per_scenario is not None and not 1 <= samples_per_scenario <= 10):
        raise ValueError('offset must be >= 0; samples-per-scenario must be 1..10')
    rows = [r for r in read_jsonl(ROOT/'dataset/text/testset.jsonl') if r['tokens'] == LENGTHS[length]]
    scenarios, datasets, case_ids = words(scenarios), words(datasets), words(case_ids)
    for label, requested, field in (('scenario', scenarios, 'scenario'), ('dataset', datasets, 'dataset'),
                                     ('case ID', case_ids, 'id')):
        unknown = set(requested) - {r[field] for r in rows}
        if unknown:
            raise ValueError(f'Unknown {label} for {length}: {", ".join(sorted(unknown))}')
    if case_ids and (samples_per_scenario is not None or offset):
        raise ValueError('Explicit case IDs cannot be combined with per-scenario sampling or offset')
    filtered = [r for r in rows if (not scenarios or r['scenario'] in scenarios)
                and (not datasets or r['dataset'] in datasets)]
    if case_ids:
        excluded = set(case_ids) - {r['id'] for r in filtered}
        if excluded:
            raise ValueError('Case IDs excluded by scenario/dataset filters: ' + ', '.join(sorted(excluded)))
        filtered = [r for r in filtered if r['id'] in case_ids]
    else:
        counts = Counter()
        selected = []
        for row in filtered:
            index = counts[row['scenario']]
            counts[row['scenario']] += 1
            if index >= offset and (samples_per_scenario is None or index < offset + samples_per_scenario):
                selected.append(row)
        filtered = selected
    if not filtered:
        raise ValueError('No cases selected; check filters and offset')
    return filtered


def ids_from_file(path):
    return [line.strip() for line in Path(path).read_text(encoding='utf-8-sig').splitlines()
            if line.strip() and not line.lstrip().startswith('#')]

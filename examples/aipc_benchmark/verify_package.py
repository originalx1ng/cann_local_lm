"""Verify the relocated text/media assets against their pinned checksums."""
from collections import Counter
from pathlib import Path
import argparse
from common import ROOT, DATASET_SHA, SCENARIOS, read_jsonl, sha256


def verify(root=ROOT):
    root = Path(root).resolve()
    seen = set()
    for line in (root / 'assets.sha256').read_text(encoding='utf-8').splitlines():
        digest, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path in seen:
            raise ValueError('Invalid or duplicate manifest path: ' + relative)
        seen.add(path)
        if not path.is_file() or sha256(path) != digest:
            raise ValueError('Missing or modified asset: ' + relative)
    if not seen:
        raise ValueError('Empty asset manifest')
    path = root / 'dataset/text/testset.jsonl'
    if sha256(path) != DATASET_SHA:
        raise ValueError('Pinned text dataset SHA-256 differs')
    rows = read_jsonl(path)
    expected = {(s, n): 10 for s in SCENARIOS for n in (1024, 4096, 32768)}
    if len({r['id'] for r in rows}) != 240 or Counter((r['scenario'], r['tokens']) for r in rows) != expected:
        raise ValueError('Expected 240 unique cases, 8 scenarios x 3 lengths x 10')
    if any(r.get('tools') or any(not isinstance(m['content'], str) for m in r['messages']) for r in rows):
        raise ValueError('Unexpected tool or media inputs in the fixed text suite')
    return {'assets': len(seen), 'text_cases': len(rows), 'per_bucket': 80, 'dataset_sha256': DATASET_SHA}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=ROOT)
    print(verify(parser.parse_args().root))

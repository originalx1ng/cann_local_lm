"""Small, offline helpers shared by the benchmark CLI and report tools."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
DATASET_SHA = 'fe8f84cf895d5ba1b3efe981e73c1a496d13a75351164ce170b3a7c5f41c1b7d'
SCENARIOS = ('knowledge_qa', 'instruction_following', 'long_context', 'math_logic',
             'coding', 'general_agent', 'search_agent', 'multilingual')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def profile(model):
    value = read_json(ROOT / 'configs/models.json')[model]
    return dict(value, id=model)

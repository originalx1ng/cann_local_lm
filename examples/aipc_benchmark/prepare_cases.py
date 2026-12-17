"""Render the real model template; device tokenizer performs final exact alignment."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from common import REPO, DATASET_SHA, SCENARIOS, profile, read_json, sha256, write_json
from verify_package import verify
from selection import select_cases

MARKER = 'AIPC_BODY_09e80284cf614ae780b0c23989a73f4c'


def render_parts(row, template, context):
    messages = deepcopy(row['messages'])
    body_index = max((i for i, m in enumerate(messages[:-1]) if m['role'] == 'user'),
                     key=lambda i: len(messages[i]['content']))
    body = messages[body_index]['content']
    if any(MARKER in m['content'] for m in messages):
        raise ValueError('Alignment marker collides with source')
    original = template.render(messages=messages, **context)
    messages[body_index]['content'] = MARKER
    marked = template.render(messages=messages, **context)
    if marked.count(MARKER) != 1:
        raise ValueError('Template must preserve one body marker')
    prefix, suffix = marked.split(MARKER)
    # A template may trim message edges, but must not transform body/task content.
    if prefix + body + suffix != original:
        body = body.strip()
    if prefix + body + suffix != original or row['messages'][-1]['content'].strip() not in suffix:
        raise ValueError('Template transforms the protected task or body')
    return dict(prefix=prefix, body=body, suffix=suffix)


def prepare(model, output, hf_dir=None, samples_per_scenario=None, *, scenarios=None,
            datasets=None, case_ids=None, offset=0, length='1k', max_tokens=50):
    if length != '1k':
        raise ValueError('Only 1k text execution is supported; 4k/32k and media are archived only')
    if not 1 <= max_tokens <= 512:
        raise ValueError('max-tokens must be 1..512')
    verify()
    rows = select_cases(length, scenarios, datasets, case_ids, samples_per_scenario, offset)
    cfg = profile(model)
    hf = Path(hf_dir) if hf_dir else REPO / cfg['hf_dir']
    config = read_json(hf / 'tokenizer_config.json')
    template_path = hf / 'chat_template.jinja'
    source = template_path.read_text(encoding='utf-8') if template_path.exists() else config['chat_template']
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                      extensions=['jinja2.ext.loopcontrols', 'jinja2.ext.do'])
    def fail(message):
        raise ValueError(message)
    env.globals['raise_exception'] = fail
    env.filters['tojson'] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
    template = env.from_string(source)
    context = {k: (v.get('content') if isinstance(v, dict) else v) for k, v in config.items() if k.endswith('_token')}
    context.update(add_generation_prompt=True, enable_thinking=False, tools=None)
    cases = []
    for row in rows:
        cases.append(dict(id=row['id'], scenario=row['scenario'], dataset=row['dataset'],
                          target_tokens=1024, task_sha256=row['meta']['task_sha256'],
                          **render_parts(row, template, context)))
    warmup = template.render(messages=[{'role': 'user', 'content': 'Reply with the word ready.'}], **context)
    payload = dict(schema='cann-aipc/v1', model=cfg, cases=cases, warmup=warmup,
                   expected_requests=len(cases), max_tokens=max_tokens, context_reserve=128,
                   temperature=0, top_p=1, repeats=1, thinking=False, decode_guard=False,
                   dataset_sha256=DATASET_SHA, tokenizer_sha256=sha256(hf / 'tokenizer.json'),
                   template_sha256=hashlib.sha256(source.encode()).hexdigest(),
                   scope=('full_1k' if len(cases) == 80 else 'smoke'
                          if len(cases) == 8 and {r['scenario'] for r in cases} == set(SCENARIOS)
                          else 'custom') if max_tokens == 50 else 'custom',
                   selection=dict(length=length, scenarios=scenarios, datasets=datasets, case_ids=case_ids,
                                  samples_per_scenario=samples_per_scenario, offset=offset),
                   measurement_boundary='native GenerateAsync -> callback / RequestWait; template/alignment excluded')
    write_json(output, payload)
    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=['gemma', 'qwen3.5'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--hf-dir', type=Path)
    parser.add_argument('--samples-per-scenario', type=int)
    args = parser.parse_args()
    data = prepare(args.model, args.out, args.hf_dir, args.samples_per_scenario)
    print(f"Prepared {data['expected_requests']} cases; final alignment runs on device")

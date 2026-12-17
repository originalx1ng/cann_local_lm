"""Selection and orchestration contracts; device execution is explicitly simulated."""
import json
from pathlib import Path
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cli
import build as builds
from common import read_json, write_json, sha256
from selection import select_cases
from prepare_cases import prepare
from summarize import summarize
from compare import compare


def plan(*options):
    return cli.make_plan(cli.parser().parse_args(['plan', '--model', 'gemma', *options]))


def test_default_full_and_exact_id_selection():
    assert plan()['cases_per_model'] == 8
    assert plan('--all-cases')['cases_per_model'] == 80
    chosen = ['perf-coding-1k-008', 'perf-coding-1k-009']
    assert [r['id'] for r in plan('--case-ids', *chosen)['cases']] == chosen


def test_filters_and_offset_are_deterministic():
    chosen = plan('--scenarios', 'coding,math_logic', '--samples-per-scenario', '2', '--offset', '3')
    assert chosen['scenarios'] == {'math_logic': 2, 'coding': 2}
    assert all(r['id'].endswith(('003', '004')) for r in chosen['cases'])
    assert plan('--datasets', 'humaneval')['scenarios'] == {'coding': 1}


@pytest.mark.parametrize('options', [
    ['--scenarios', 'codng'], ['--datasets', 'typo'], ['--case-ids', 'missing'],
    ['--case-ids', 'perf-coding-1k-000', '--scenarios', 'math_logic'],
    ['--offset', '-1'], ['--offset', '10'], ['--max-tokens', '0'],
    ['--case-ids', 'perf-coding-1k-000', '--offset', '1']])
def test_invalid_filters_rejected_before_execution(options):
    with pytest.raises(ValueError): plan(*options)


def test_case_file_has_no_implicit_limit(tmp_path):
    path = tmp_path/'ids.txt'
    path.write_text('# explicit cases\nperf-coding-1k-008\nperf-coding-1k-009\n', encoding='utf-8-sig')
    assert plan('--cases-file', str(path))['cases_per_model'] == 2
    path.write_text('# none\n', encoding='utf-8')
    with pytest.raises(ValueError, match='no case IDs'): plan('--cases-file', str(path))


def test_dry_run_does_not_touch_output_or_tools(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('Dry run attempted execution')
    monkeypatch.setattr(cli, 'tools_config', forbidden)
    monkeypatch.setattr(cli, 'prepare', forbidden)
    output = tmp_path/'untouched'
    assert cli.main(['run', '--model', 'all', '--diagnostic', '--dry-run', '--out', str(output)]) == 0
    assert not output.exists()


def test_archived_lengths_are_queryable_but_not_executable(tmp_path):
    assert len(select_cases('4k')) == 80
    assert not plan('--length', '32k')['runnable']
    output = tmp_path/'unsupported'
    with pytest.raises(ValueError, match='Only 1k'):
        cli.main(['run', '--model', 'gemma', '--length', '4k', '--out', str(output)])
    assert not output.exists()


@pytest.fixture
def hf(tmp_path):
    folder = tmp_path/'hf'; folder.mkdir()
    write_json(folder/'tokenizer_config.json', {})
    (folder/'tokenizer.json').write_text('{}', encoding='utf-8')
    (folder/'chat_template.jinja').write_text(
        '{% for m in messages %}<{{m.role}}>{{m.content}}</{{m.role}}>{% endfor %}<assistant>', encoding='utf-8')
    return folder


def test_prepared_subset_preserves_identity_and_protocol(tmp_path, hf):
    data = prepare('gemma', tmp_path/'cases.json', hf, case_ids=['perf-coding-1k-009'], max_tokens=24)
    assert data['scope'] == 'custom' and data['max_tokens'] == 24
    case = data['cases'][0]
    original = select_cases(case_ids=[case['id']])[0]
    assert case['target_tokens'] == 1024 and case['task_sha256'] == original['meta']['task_sha256']
    assert original['messages'][-1]['content'].strip() in case['suffix']


def fake_run(folder, failed=False):
    data = read_json(folder/'cases.json')
    rows = []
    for index, case in enumerate(data['cases']):
        rows.append(dict(id=case['id'], scenario=case['scenario'], dataset=case['dataset'],
                         model=data['model']['id'], status='failed' if failed else 'ok',
                         error='synthetic device failure' if failed else None,
                         target_tokens=1024, input_tokens=1024, completion_tokens=20, finish_reason=0,
                         context_id=index+1, fresh_context=True, reported_cached_tokens=None,
                         dataset_sha256=data['dataset_sha256'], task_sha256=case['task_sha256'],
                         start_us=100000, end_us=2200000,
                         tokens=[dict(id=i, timestamp_us=200000+i*40000, text='x', special=False) for i in range(20)]))
    (folder/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
    write_json(folder/'capture.json', dict(target='SIMULATED', remote='/fixture', exit_code=1 if failed else 0))
    return summarize(folder)


@pytest.fixture
def fake_runtime(monkeypatch, hf):
    calls = []
    real_prepare = cli.prepare
    monkeypatch.setattr(cli, 'prepare', lambda model, output, ignored, **kwargs: real_prepare(model, output, hf, **kwargs))
    monkeypatch.setattr(cli, 'tools_config', lambda *args: {'hdc': 'SIMULATED'})
    def build(folder, tools):
        calls.append(('build', folder.name))
        return {}
    def reuse(source, folder, diagnostic):
        calls.append(('reuse', folder.name))
        return {}
    def instrument(folder, tools): calls.append(('instrument', folder.name))
    monkeypatch.setattr(cli, 'build', build)
    monkeypatch.setattr(cli, 'reuse_build', reuse)
    monkeypatch.setattr(cli, 'instrument', instrument)
    return calls


@pytest.mark.parametrize('keep_going', [False, True])
def test_models_serial_failure_policy_and_missing_reports(tmp_path, monkeypatch, fake_runtime, keep_going):
    ran = []
    def capture(folder, *args, **kwargs):
        ran.append(folder.name)
        return fake_run(folder, failed=len(ran) == 1)
    monkeypatch.setattr(cli, 'capture', capture)
    output = tmp_path/'batch'
    options = ['run', '--model', 'gemma', 'qwen3.5', '--scenarios', 'coding', '--out', str(output)]
    if keep_going: options.append('--keep-going')
    assert cli.main(options) == 1
    assert ran == (['gemma', 'qwen3.5'] if keep_going else ['gemma'])
    table = read_json(output/'comparison/comparison.json')
    assert table[0]['failed'] == 1
    assert table[1]['valid'] == int(keep_going)
    assert table[1]['missing'] == int(not keep_going)
    assert len([c for c in fake_runtime if c[0] == 'build']) == 1
    assert (output/'progress.html').exists()


def test_timeout_never_starts_second_model_even_with_keep_going(tmp_path, monkeypatch, fake_runtime):
    ran = []
    def capture(folder, *args, **kwargs):
        ran.append(folder.name)
        raise RuntimeError('synthetic timeout; device may still run')
    monkeypatch.setattr(cli, 'capture', capture)
    output = tmp_path/'timeout'
    with pytest.raises(RuntimeError, match='synthetic timeout'):
        cli.main(['run', '--model', 'all', '--scenarios', 'coding', '--keep-going', '--out', str(output)])
    assert len(ran) == 1
    assert 'synthetic timeout' in read_json(output/'execution.json')['error']


def test_diagnostic_mode_routes_and_excludes_comparison(tmp_path, monkeypatch, fake_runtime):
    def forbidden(*args, **kwargs): raise AssertionError('Normal capture selected in diagnostic mode')
    monkeypatch.setattr(cli, 'capture', forbidden)
    monkeypatch.setattr(cli, 'run_diagnostic', lambda folder, *args, **kwargs: fake_run(folder))
    output = tmp_path/'diag'
    assert cli.main(['run', '--model', 'all', '--scenarios', 'coding', '--diagnostic', '--max-tokens', '24', '--out', str(output)]) == 0
    assert len([c for c in fake_runtime if c[0] == 'instrument']) == 2
    assert not (output/'comparison').exists()
    report = read_json(output/'gemma/summary.json')
    assert report['status'] == 'diagnostic_complete' and report['max_tokens'] == 24
    assert '生成上限 24' in (output/'gemma/report.html').read_text(encoding='utf-8')
    with pytest.raises(ValueError, match='Diagnostic'):
        compare([output/'gemma'], output/'forbidden')


def test_reuse_rejects_diagnostic_binaries_in_normal_mode(tmp_path, monkeypatch):
    source = tmp_path/'source'; source.mkdir()
    runner = tmp_path/'benchmark_text.cpp'; runner.write_text('fixture', encoding='utf-8')
    monkeypatch.setattr(builds, 'ROOT', tmp_path)
    write_json(source/'build.json', dict(runner_source_sha256=sha256(runner), source_sha256={},
                                       diagnostic_probe_sha256='probe', binaries={}))
    with pytest.raises(ValueError, match='Diagnostic binary'):
        builds.reuse_build(source, tmp_path/'out')


def test_multiple_model_directory_override_rejected(tmp_path):
    args = cli.parser().parse_args(['run', '--model', 'all', '--model-dir', '/one-model'])
    with pytest.raises(ValueError, match='exactly one model'): cli.make_plan(args)


def test_custom_limit_reaches_reports_and_comparison(tmp_path, monkeypatch, fake_runtime):
    monkeypatch.setattr(cli, 'capture', lambda folder, *args, **kwargs: fake_run(folder))
    output = tmp_path/'custom'
    assert cli.main(['run', '--model', 'all', '--scenarios', 'coding', '--max-tokens', '24', '--out', str(output)]) == 0
    assert read_json(output/'gemma/summary.json')['status'] == 'selection_complete'
    assert '生成上限 24' in (output/'comparison/comparison.html').read_text(encoding='utf-8')
    cases = read_json(output/'gemma/cases.json'); cases['max_tokens'] = 50
    write_json(output/'gemma/cases.json', cases)
    with pytest.raises(ValueError, match='Different samples/protocols'):
        compare([output/'gemma', output/'qwen3.5'], tmp_path/'mixed')


def test_existing_output_is_not_overwritten(tmp_path):
    marker = tmp_path/'keep.txt'; marker.write_text('existing evidence', encoding='utf-8')
    with pytest.raises(FileExistsError):
        cli.main(['prepare', '--model', 'gemma', '--out', str(tmp_path)])
    assert marker.read_text(encoding='utf-8') == 'existing evidence'
    assert not (tmp_path/'plan.json').exists()

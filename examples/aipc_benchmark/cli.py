"""Unified offline selection, build, device execution, diagnostics and reporting."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import sys
import uuid
from common import ROOT, DATASET_SHA, profile, read_json, write_json
from build import build, reuse_build, tools_config
from prepare_cases import prepare
from selection import LENGTHS, words, select_cases, ids_from_file
from verify_package import verify
from summarize import summarize
from capture import capture
from progress import observe, publish
from compare import compare
from diagnostics.prepare_ndk_probe import instrument, mark_diagnostic
from diagnostics.run_ndk_probe import run as run_diagnostic


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest='command', required=True)
    sub.add_parser('verify', help='Verify archived dataset hashes')
    report = sub.add_parser('summarize', help='Regenerate one run report, without a device')
    report.add_argument('run_dir', type=Path)
    comparison = sub.add_parser('compare', help='Compare normal runs with identical samples/protocol')
    comparison.add_argument('run_dirs', nargs='+', type=Path)
    comparison.add_argument('--out', required=True, type=Path)
    for action in ('list', 'plan', 'prepare', 'build', 'run'):
        p = sub.add_parser(action, help={
            'list': 'List models, scenarios, datasets and available case IDs',
            'plan': 'Preview exact selected cases; no build, files or device access',
            'prepare': 'Render selected cases only', 'build': 'Prepare, build and sign; no device access',
            'run': 'Run selected cases; defaults to 1 case per scenario (8 total)'}[action])
        p.add_argument('--length', type=str.lower, choices=LENGTHS, default='1k')
        p.add_argument('--scenarios', nargs='+', help='Scenario names, separated by spaces or commas')
        p.add_argument('--datasets', nargs='+', help='Source dataset names; discover with list')
        if action == 'list':
            p.add_argument('--show-ids', action='store_true')
            p.add_argument('--json', action='store_true')
            continue
        p.add_argument('--model', nargs='+', required=True, help='gemma, qwen3.5, or all; models run serially')
        sample = p.add_mutually_exclusive_group()
        sample.add_argument('--samples-per-scenario', type=int, choices=range(1, 11))
        sample.add_argument('--all-cases', action='store_true', help='All cases matching filters (80 without filters)')
        sample.add_argument('--case-ids', nargs='+', help='Exact case IDs; no implicit sampling')
        sample.add_argument('--cases-file', type=Path, help='UTF-8 file: one case ID per line; # comments allowed')
        p.add_argument('--offset', type=int, default=0, help='Skip N cases in each filtered scenario before sampling')
        p.add_argument('--max-tokens', type=int, default=50, help='Generation limit, 1..512; default 50')
        p.add_argument('--diagnostic', action='store_true', help='Raw NNRuntime codes + live system logs; not a performance score')
        p.add_argument('--memory-components', action='store_true', help='Debug allocation ledger + PSS/DMA sampling; requires --isolate-cases')
        p.add_argument('--isolate-cases', action='store_true', help='Fresh process/model/warmup per case; verify process exit before next case')
        p.add_argument('--json', action='store_true', help='Print plan as JSON')
        if action == 'plan':
            continue
        p.add_argument('--out', type=Path, help='New output folder; never overwrites a run')
        p.add_argument('--hf-dir', type=Path, help='Host tokenizer/template override; single model only')
        p.add_argument('--sdk'); p.add_argument('--java'); p.add_argument('--signer'); p.add_argument('--hdc')
        p.add_argument('--target'); p.add_argument('--model-dir', help='Device model root override; single model only')
        p.add_argument('--timeout', type=int, default=86400, help='Whole-run timeout in seconds, per model')
        p.add_argument('--reuse-build', type=Path, help='Reuse hash-verified binaries; omit to build current source')
        p.add_argument('--dry-run', action='store_true', help='Only print the plan; no files or device access')
        p.add_argument('--keep-going', action='store_true', help='Continue to next model after a finished failed run; never after timeout/disconnect')
    return result


def make_plan(args):
    if args.memory_components and not args.isolate_cases:
        raise ValueError('--memory-components requires --isolate-cases')
    if args.isolate_cases and args.diagnostic:
        raise ValueError('--isolate-cases uses its own memory/log collection; omit --diagnostic')
    models = words(args.model)
    if models == ['all']:
        models = list(read_json(ROOT/'configs/models.json'))
    if not models or set(models) - set(read_json(ROOT/'configs/models.json')):
        raise ValueError('Use --model gemma, qwen3.5, or all (all must be used alone)')
    if len(models) > 1 and (getattr(args, 'hf_dir', None) or getattr(args, 'model_dir', None)):
        raise ValueError('--hf-dir/--model-dir overrides require exactly one model')
    if not 1 <= args.max_tokens <= 512:
        raise ValueError('max-tokens must be 1..512')
    if getattr(args, 'timeout', 1) <= 0:
        raise ValueError('timeout must be positive')
    ids = ids_from_file(args.cases_file) if args.cases_file else words(args.case_ids)
    if (args.cases_file or args.case_ids) and not ids:
        raise ValueError('Explicit selection contains no case IDs')
    count = args.samples_per_scenario
    if count is None and not args.all_cases and not ids:
        count = 1
    rows = select_cases(args.length, args.scenarios, args.datasets, ids, count, args.offset)
    return dict(models=models, length=args.length, input_tokens=LENGTHS[args.length],
                runnable=args.length == '1k', mode='memory_diagnostic' if args.memory_components else 'diagnostic' if args.diagnostic else 'benchmark',
                isolate_cases=args.isolate_cases, memory_components=args.memory_components,
                max_tokens=args.max_tokens, dataset_sha256=DATASET_SHA,
                cases_per_model=len(rows), total_requests=len(rows)*len(models),
                scenarios=dict(Counter(r['scenario'] for r in rows)),
                cases=[dict(id=r['id'], scenario=r['scenario'], dataset=r['dataset']) for r in rows])


def show_plan(plan, as_json=False):
    if as_json:
        print(json.dumps(plan, ensure_ascii=False, indent=2)); return
    print('MODELS:', ', '.join(profile(m)['label'] for m in plan['models']))
    print(f"PLAN: {plan['mode']}; {plan['length']}; {plan['cases_per_model']} cases/model; "
          f"{plan['total_requests']} total; max_tokens={plan['max_tokens']}")
    if not plan['runnable']:
        print('ARCHIVED ONLY: current device workflow supports 1k text; execution will be rejected')
    for row in plan['cases']:
        print(f"  {row['id']}  [{row['dataset']}]")


def run_selected(args, plan):
    if not plan['runnable']:
        raise ValueError('Only 1k text execution is supported; use list/plan for archived 4k/32k data')
    if args.isolate_cases:
        from isolated import run_isolated
        return run_isolated(args, plan)
    out = (args.out or ROOT/'output'/f'{"-".join(plan["models"])}-{args.length}-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}').resolve()
    if len(plan['models']) == 1 and not re.fullmatch(r'[A-Za-z0-9_.-]+', out.name):
        raise ValueError('Output folder name must use ASCII letters, digits, dots, underscores or hyphens')
    out.mkdir(parents=True, exist_ok=False)
    print('RESULTS', out, flush=True)
    folders = [out if len(plan['models']) == 1 else out/model for model in plan['models']]
    rows = []
    write_json(out/'plan.json', plan)
    for model, folder in zip(plan['models'], folders):
        if folder != out: folder.mkdir()
        data = prepare(model, folder/'cases.json', args.hf_dir,
                       case_ids=[r['id'] for r in plan['cases']], length=args.length, max_tokens=args.max_tokens)
        if args.diagnostic:
            mark_diagnostic(folder); data = read_json(folder/'cases.json')
        rows.append(dict(run=folder.name, run_dir=str(folder), model=data['model']['label'],
                         scope=data['scope'], expected=len(data['cases']), recorded=0, status='排队等待'))
    def save(status, error=None):
        write_json(out/'execution.json', dict(status=status, mode=plan['mode'], runs=rows, error=error))
        publish(out, rows, status, error)
    if args.command == 'prepare':
        for row in rows: row['status'] = '用例已准备，尚未执行'
        save('用例准备完成'); return 0
    failure = False
    active = 0
    reuse = args.reuse_build
    try:
        tools = tools_config(args.sdk, args.java, args.signer, args.hdc)
        for active, folder in enumerate(folders):
            rows[active]['status'] = '构建 / 签名'
            save('正在构建')
            info = reuse_build(reuse, folder, args.diagnostic) if reuse else build(folder, tools)
            if args.diagnostic and not info.get('diagnostic_probe_sha256'):
                instrument(folder, tools)
            reuse = folder
            if args.command == 'build':
                rows[active]['status'] = '构建完成，尚未执行'; continue
            def update(path, device):
                try:
                    rows[active] = observe(path, device)
                    save(f'串行测试：{active+1}/{len(folders)} 个模型 · {plan["mode"]}')
                except (OSError, ValueError, RuntimeError) as error:
                    with (out/'progress-errors.log').open('a', encoding='utf-8') as log:
                        log.write(str(error)+'\n')
            execute = run_diagnostic if args.diagnostic else capture
            result = execute(folder, tools['hdc'], args.target, model_dir=args.model_dir,
                             timeout=args.timeout, on_progress=update)
            total = result['tables'][0]
            rows[active].update(recorded=total['recorded'], successful=total['valid'], failed=total['failed'],
                                status='已完成' if result['status'] != 'incomplete' else '执行失败')
            print(result['status'], folder/'report.html', flush=True)
            if result['status'] == 'incomplete':
                failure = True
                if not args.keep_going:
                    for row in rows[active+1:]: row['status'] = '未执行：前一模型失败'
                    break
        if args.command == 'run' and len(folders) > 1 and not args.diagnostic:
            compare(folders, out/'comparison')
        save('构建完成' if args.command == 'build' else '测试结束：存在失败' if failure else '测试完成')
        return 1 if failure else 0
    except BaseException as error:
        failure = str(error) or type(error).__name__
        rows[active]['status'] = '构建或监控异常；如已启动请检查设备状态'
        for row in rows[active+1:]: row['status'] = '未执行：前序异常'
        if args.command == 'run' and len(folders) > 1 and not args.diagnostic:
            try: compare(folders, out/'comparison')
            except Exception as report_error:
                write_json(out/'report-error.json', dict(error=str(report_error)))
        save('异常结束；保留证据', failure)
        raise


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == 'verify': print(verify()); return 0
    if args.command == 'summarize':
        if (args.run_dir/'plan.json').exists() and read_json(args.run_dir/'plan.json').get('isolate_cases'):
            from isolated import summarize_isolated
            summarize_isolated(args.run_dir)
            report = 'detailed-report.html' if (args.run_dir/'detailed-report.html').exists() else 'components-overview.html'
            print(args.run_dir/report); return 0
        result = summarize(args.run_dir); print(result['status'], args.run_dir/'report.html'); return 0
    if args.command == 'compare':
        compare(args.run_dirs, args.out); print(args.out/'comparison.html'); return 0
    if args.command == 'list':
        rows = select_cases(args.length, args.scenarios, args.datasets)
        data = dict(models=read_json(ROOT/'configs/models.json'), length=args.length,
                    runnable=args.length == '1k', archived_media=['HiDream images', 'Wan videos'],
                    scenarios=dict(Counter(r['scenario'] for r in rows)),
                    datasets=dict(Counter(r['dataset'] for r in rows)),
                    case_ids=[r['id'] for r in rows])
        if args.json: print(json.dumps(data, ensure_ascii=False, indent=2))
        else:
            print('MODELS:', ', '.join(f'{k} ({v["label"]})' for k,v in data['models'].items()))
            print('LENGTH:', args.length, '(runnable)' if data['runnable'] else '(archived only)')
            print('SCENARIOS:', json.dumps(data['scenarios'], ensure_ascii=False))
            print('DATASETS:', json.dumps(data['datasets'], ensure_ascii=False))
            print('MEDIA: HiDream / Wan archived only; current models run text only')
            if args.show_ids: print('\n'.join(data['case_ids']))
        return 0
    plan = make_plan(args)
    show_plan(plan, args.json)
    if args.command == 'plan' or args.dry_run: return 0
    return run_selected(args, plan)


if __name__ == '__main__':
    try: sys.exit(main())
    except KeyboardInterrupt:
        print('Interrupted. Check the device runner and lock before starting another run.', file=sys.stderr); sys.exit(130)
    except (OSError, ValueError, RuntimeError) as error:
        print('ERROR:', error, file=sys.stderr); sys.exit(1)

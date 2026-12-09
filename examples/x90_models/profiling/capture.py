"""Build-independent device capture, based on the historical capture_memory.py flow."""
import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import statistics
import subprocess
import tarfile
import tempfile
import time

import device
from stream_samples import unpack_stream

HERE = Path(__file__).resolve().parent


def load_profile(model):
    profiles = json.loads((HERE / 'models.json').read_text(encoding='utf-8'))
    profile = dict(profiles[model], id=model)
    if profile['model_subdir'] not in ('.', 'e2e'):
        raise ValueError('Unsupported model subdirectory')
    return profile


@contextmanager
def keep_awake():
    device.shell('power-shell timeout -o 2100000')
    try:
        yield
    finally:
        device.shell('power-shell timeout -r')


def summarize(out, expected_requests):
    with (out / 'memory-metrics.csv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = []
    for row in rows:
        ttft = int(row['ttft_us'])
        start, end, elapsed = (int(row[k]) for k in ('start_us', 'end_us', 'request_us'))
        if int(row['status']) != 0 or ttft < 0 or int(row['visible_tokens']) < 1:
            raise RuntimeError(f"Request failed or produced no token: {row['case']}")
        if end - start != elapsed or not 0 <= ttft <= elapsed:
            raise RuntimeError('Inconsistent request timestamps')
        result.append(dict(case=row['case'], repeat=int(row['repeat']), ttft_ms=ttft / 1000,
                           e2e_ms=elapsed / 1000, visible_tokens=int(row['visible_tokens']),
                           with_context_prepare_ms=(end - int(row['prepare_start_us'])) / 1000,
                           finish_reason=int(row['finish_reason'])))
    if len(result) != expected_requests:
        raise RuntimeError(f'Expected {expected_requests} requests, received {len(result)}')
    build = json.loads((out / 'build.json').read_text(encoding='utf-8'))
    summary = dict(model=build['model'], build=build, requests=result,
                   ttft_definition='GenerateAsync entry to first token callback (including special tokens)',
                   e2e_definition='GenerateAsync entry to RequestWait return; excludes model load, build, transfer and context setup',
                   median_ttft_ms=statistics.median(r['ttft_ms'] for r in result),
                   median_e2e_ms=statistics.median(r['e2e_ms'] for r in result))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    lines = [f"Model: {build['model']}", f"Engine compile+link: {build['engine_compile_link_s']:.3f} s ({build['build_kind']})",
             'TTFT: input submission -> first token callback; E2E: input submission -> RequestWait completion.',
             'Model loading, context setup, file transfer and host build are outside request E2E.']
    for row in result:
        lines.append(f"{row['case']}[{row['repeat']}]: TTFT={row['ttft_ms']:.3f} ms; "
                     f"E2E={row['e2e_ms']:.3f} ms; tokens={row['visible_tokens']}")
    lines.append(f"Median TTFT={summary['median_ttft_ms']:.3f} ms; median E2E={summary['median_e2e_ms']:.3f} ms")
    (out / 'summary.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    return summary


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--model', required=True, choices=['gemma', 'qwen3.5'])
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--suite', choices=['smoke', 'dialogue'], default='smoke')
    parser.add_argument('--max-tokens', type=int, default=24, choices=range(1, 129), metavar='1..128')
    parser.add_argument('--interval-ms', type=int, choices=[250, 500, 1000], default=250)
    parser.add_argument('--target')
    parser.add_argument('--hdc', default='hdc')
    parser.add_argument('--model-dir', required=True)
    args = parser.parse_args()
    profile = load_profile(args.model)
    out = args.out.resolve()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', out.name):
        raise ValueError('Result directory name must be a safe job identifier')
    # No shell interpolation of arbitrary paths; reject control characters too.
    if not args.model_dir.startswith('/') or any(c in args.model_dir for c in '\r\n\x00'):
        raise ValueError('Expected an absolute device model directory')
    device.HDC = args.hdc
    if args.target:
        device.TARGET = args.target
    else:
        response = subprocess.run([args.hdc, 'list', 'targets'], check=True, capture_output=True, text=True)
        targets = [line.strip() for line in response.stdout.splitlines() if re.fullmatch(r'[A-Za-z0-9_.:-]+', line.strip())]
        if len(targets) != 1:
            raise RuntimeError('Connect exactly one X90 device, or pass -Target explicitly')
        device.TARGET = targets[0]
    if not device.unlocked():
        raise RuntimeError('Unlock X90 and open HiShell, then run the command again')
    with keep_awake():
        model = args.model_dir.rstrip('/')
        remote = model + '/' + out.name
        quote = shlex.quote
        model_root = model if profile['model_subdir'] == '.' else model + '/' + profile['model_subdir']
        needed = ['prefill/prefill.omc', 'decode/decode.omc', 'prefill/weight', 'decode/weight', profile['meta_json'], 'tokenizer.json']
        checks = ' && '.join('test -r ' + quote(model_root + '/' + name) for name in needed)
        if 'MODEL_READY' not in device.shell(checks + ' && echo MODEL_READY').splitlines():
            raise RuntimeError('Device model is incomplete: ' + model)
        build = json.loads((out / 'build.json').read_text(encoding='utf-8'))
        if build['model'] != args.model or build['debug'] != args.debug:
            raise RuntimeError('Build model/macro and requested runtime settings do not match; rebuild first')
        for name, field in [('profile-dialogue', 'runner_sha256'), ('libcann_lm_engine.so', 'engine_sha256')]:
            if hashlib.sha256((out / name).read_bytes()).hexdigest() != build[field]:
                raise RuntimeError('Binary differs from build manifest: ' + name)
        files = [HERE / 'run_device.sh', HERE / 'sample_memory_stream.sh', HERE / 'run_with_debug.sh', *sorted(HERE.glob('*.txt'))]
        for path in files:
            shutil.copyfile(path, out / path.name)
        for name in ['profile_dialogue.cpp', 'model_profile.h', 'models.json', 'capture.py', 'device.py', 'stream_samples.py', 'build.ps1']:
            shutil.copyfile(HERE / name, out / name)
        (out / 'model-profile.json').write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding='utf-8')
        with tarfile.open(out / 'binaries.tar', 'w') as archive:
            for name in ['profile-dialogue', 'libcann_lm_engine.so']:
                archive.add(out / name, arcname=name)
        if 'CREATED' not in device.shell('mkdir ' + quote(remote) + ' && echo CREATED').splitlines():
            raise RuntimeError('Could not create fresh device job directory')
        # ASCII staging names avoid HDC Windows path encoding problems.
        with tempfile.TemporaryDirectory(prefix='x90-profile-') as tmp:
            for path in [out / 'binaries.tar', out / 'model-profile.json', *[out / p.name for p in files]]:
                shutil.copyfile(path, Path(tmp) / path.name)
                device.hdc('file', 'send', path.name, remote + '/', cwd=tmp)
        # HiShell sees the user Documents alias; HDC uses the physical media path.
        shell_remote = remote.replace('/storage/media/100/local/files/Docs/', '/storage/Users/currentUser/', 1)
        flag = '--debug' if args.debug else '--no-debug'
        command = f'sh {quote(shell_remote + "/run_device.sh")} {flag} {args.max_tokens} {args.suite} {profile["model_subdir"]}'
        # device.launch quotes its text argument with single quotes.
        if "'" in command:
            raise ValueError('Device paths with spaces/quotes are unsupported by the HiShell text input helper')
        capture = dict(job=out.name, remote=remote, command=command, target=device.TARGET,
                       debug=args.debug, suite=args.suite, model=profile['label'], model_id=args.model, model_profile=profile,
                       interval_s=args.interval_ms / 1000 if args.debug else None,
                       expected_requests=1 if args.suite == 'smoke' else 16, max_output_tokens=args.max_tokens,
                       prefix_cache_enabled=False, exit_code=None,
                       input_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.txt')})
        def save():
            (out / 'capture.json').write_text(json.dumps(capture, indent=2), encoding='utf-8')
        save()
        print('MODEL', profile['label'], flush=True)
        print('RESULTS', out, flush=True)
        print('HISHELL_COMMAND', command, flush=True)
        print('Internal trace and external memory sampling:', 'ON' if args.debug else 'OFF', flush=True)
        sampler = None
        try:
            with (out / 'sampler.log').open('wb') as log:
                if args.debug:
                    sampler = subprocess.Popen([args.hdc, '-t', device.TARGET, 'shell',
                        f'sh {quote(remote + "/sample_memory_stream.sh")} {quote(remote)} {args.interval_ms} 0 1800000'],
                        stdout=log, stderr=subprocess.STDOUT)
                    for _ in range(20):
                        if 'READY' in device.shell(f'test -f {quote(remote + "/sampler.ready")} && echo READY'):
                            break
                        time.sleep(.25)
                    else:
                        raise RuntimeError('Device memory sampler did not become ready')
                capture['window_id'] = device.launch(command)
                if not capture['window_id']:
                    raise RuntimeError('Could not open a fresh HiShell. Unlock the screen and close unused HiShell windows, then retry.')
                save()
                deadline = time.monotonic() + (300 if args.suite == 'smoke' else 1800)
                completion = 'sampler.done' if args.debug else 'done'
                while time.monotonic() < deadline:
                    state = device.shell(f'test -f {quote(remote + "/" + completion)} && echo COMPLETE').strip()
                    if state == 'COMPLETE':
                        break
                    if sampler is not None and sampler.poll() is not None:
                        raise RuntimeError('Sampler stopped early; see sampler.log')
                    time.sleep(2)
                else:
                    raise RuntimeError('Inference timed out; inspect the retained device directory: ' + remote)
                if sampler is not None and sampler.wait(timeout=10) != 0:
                    raise RuntimeError('Memory sampler failed')
        finally:
            stop(sampler)
            # Ending the HDC client may leave the remote sampler alive. Stop only
            # this job's sampler, without changing the inference completion marker.
            if args.debug:
                try:
                    device.shell(f'touch {quote(remote + "/sampler.stop")}')
                except (RuntimeError, subprocess.TimeoutExpired):
                    pass
        with tempfile.TemporaryDirectory(prefix='x90-result-') as tmp:
            for name in device.shell('ls ' + quote(remote)).splitlines():
                name = name.strip()
                if re.fullmatch(r'[A-Za-z0-9_.-]+', name) and (name.endswith(('.csv', '.txt', '.stderr', '.stdout', '.pid')) or name in ['done', 'driver-samples.raw', 'sampler-stats.json']):
                    device.hdc('file', 'recv', remote + '/' + name, name, cwd=tmp)
                    shutil.copyfile(Path(tmp) / name, out / name)
        capture['exit_code'] = int((out / 'done').read_text().strip())
        if args.debug:
            samples = out / 'driver-samples'
            samples.mkdir()
            capture['samples'] = unpack_stream(out / 'driver-samples.raw', samples)
        save()
        if capture['exit_code']:
            raise RuntimeError('Inference failed; see memory.stderr in ' + str(out))
        summarize(out, capture['expected_requests'])
        print('OUTPUT:', flush=True)
        print((out / 'memory-short_single-0.txt').read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()

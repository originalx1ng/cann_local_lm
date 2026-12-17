"""Cross-build and sign the example in its own output tree."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from common import ROOT, REPO, read_json, sha256, write_json


def tools_config(sdk=None, java=None, signer=None, hdc=None):
    local = REPO / 'examples/x90_models/tools/local'
    settings = read_json(local / 'profile-tools.json') if (local / 'profile-tools.json').exists() else {}
    def configured(key):
        value = settings.get(key)
        if value:
            path = Path(value)
            return str(path if path.is_absolute() else (local / path).resolve())
    sdk = sdk or os.environ.get('CANN_LM_SDK_NATIVE') or configured('sdk_native')
    if not sdk:
        sdk = next((str(p) for p in (REPO.parent / 'sdk/native', REPO.parent / 'build-client/sdk/native', local / 'sdk/native') if p.is_dir()), '')
    java = java or (str(Path(os.environ['JAVA_HOME']) / 'bin/java.exe') if os.environ.get('JAVA_HOME') else None)
    java = java or configured('java') or shutil.which('java')
    signer = signer or str(local / 'binary-sign-tool.jar')
    hdc = hdc or shutil.which('hdc') or str(local / 'hdc/hdc.exe')
    values = dict(sdk_native=str(Path(sdk).resolve()), java=java, signer_jar=signer, hdc=hdc)
    for name in ('java', 'signer_jar'):
        if not values[name] or not Path(values[name]).is_file():
            raise FileNotFoundError(f'Missing {name}: {values[name]}')
    for name in ('llvm/bin/clang++.exe', 'build-tools/cmake/bin/cmake.exe', 'build-tools/cmake/bin/ninja.exe'):
        if not (Path(values['sdk_native']) / name).is_file(): raise FileNotFoundError(name)
    return values


def command(args, log):
    started = time.monotonic()
    with Path(log).open('w', encoding='utf-8') as stream:
        stream.write(json.dumps([str(a) for a in args], ensure_ascii=False) + '\n'); stream.flush()
        result = subprocess.run([str(a) for a in args], stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}); see {log}')
    return time.monotonic() - started


def reuse_build(source, out, diagnostic=False, debug=False):
    source, out = Path(source).resolve(), Path(out).resolve()
    info = read_json(source/'build.json')
    if bool(info.get('debug')) != debug:
        raise ValueError('Memory profiling requires a debug build; normal runs require debug=False. Rebuild without --reuse-build')
    if info['runner_source_sha256'] != sha256(ROOT/'benchmark_text.cpp'):
        raise ValueError('Runner source changed; omit --reuse-build to rebuild')
    if any(sha256(REPO/path) != digest for path, digest in info['source_sha256'].items()):
        raise ValueError('Engine source changed; omit --reuse-build to rebuild')
    if info.get('diagnostic_probe_sha256'):
        if not diagnostic:
            raise ValueError('Diagnostic binary cannot be reused for a normal performance run')
        if info['diagnostic_probe_sha256'] != sha256(ROOT/'diagnostics/ndk_return_probe.cpp'):
            raise ValueError('Diagnostic probe changed; rebuild')
    for name, digest in info['binaries'].items():
        if sha256(source/name) != digest:
            raise ValueError('Build hash mismatch: ' + name)
    for name in info['binaries']:
        shutil.copyfile(source/name, out/name)
    write_json(out/'build.json', info)
    return info


def build(out, tools, debug=False):
    out = Path(out).resolve(); out.mkdir(parents=True, exist_ok=True)
    sdk = Path(tools['sdk_native'])
    cache = ROOT / ('output/build-memory' if debug else 'output/build')
    cmake = sdk / 'build-tools/cmake/bin/cmake.exe'
    started = time.monotonic()
    # --fresh avoids stale SDK paths; compiled object files are still reused by Ninja.
    config_s = command([cmake, '--fresh', '-S', REPO / 'cann_local_lm/engine/ohos', '-B', cache,
                       '-G', 'Ninja', f'-DCMAKE_TOOLCHAIN_FILE={sdk}/build/cmake/ohos.toolchain.cmake',
                       f'-DCMAKE_MAKE_PROGRAM={sdk}/build-tools/cmake/bin/ninja.exe', f'-DOHOS_SDK_NATIVE={sdk}',
                       '-DOHOS_ARCH=arm64-v8a', '-DOHOS_PLATFORM=OHOS', '-DCMAKE_BUILD_TYPE=Release',
                       f'-DCANN_LM_DEBUG={int(debug)}',
                       f'-D_NLOHMANN_JSON_INCLUDE_DIR={REPO}/executorch_npu/third_party/nlohmann_json/include'], out / 'configure.log')
    engine_s = command([cmake, '--build', cache, '--target', 'cann_lm_engine', '-j', '8'], out / 'engine-build.log')
    runner_s = command([sdk / 'llvm/bin/clang++.exe', '--target=aarch64-linux-ohos', f'--sysroot={sdk}/sysroot',
                        '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror', '-fPIE', '-pie', '-pthread',
                        f'-I{REPO}/cann_local_lm/engine', f'-I{REPO}/executorch_npu/third_party/nlohmann_json/include',
                        ROOT / 'benchmark_text.cpp', f'-L{cache}', '-lcann_lm_engine', '-o', out / 'benchmark-text.unsigned'],
                       out / 'runner-build.log')
    for source, name in ((out / 'benchmark-text.unsigned', 'benchmark-text'),
                         (cache / 'libcann_lm_engine.so', 'libcann_lm_engine.so'),
                         (cache / 'libc++_shared.so', 'libc++_shared.so')):
        command([tools['java'], '-jar', tools['signer_jar'], 'sign', '-inFile', source,
                 '-outFile', out / name, '-selfSign', '1'], out / f'sign-{name}.log')
    git = subprocess.run(['git', '-c', f'safe.directory={REPO.as_posix()}', 'rev-parse', 'HEAD'],
                         cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()
    # Hash actual compiled source inputs as well: HEAD alone misses local edits.
    source_files = sorted(p for p in (REPO / 'cann_local_lm/engine').rglob('*') if p.suffix in ('.h', '.cpp', '.cc') and 'external' not in str(p))
    info = dict(git_head=git, debug=debug, configure_s=config_s, engine_compile_link_s=engine_s,
                runner_compile_link_s=runner_s, total_build_s=time.monotonic() - started,
                tools=tools, binaries={n:sha256(out / n) for n in ('benchmark-text','libcann_lm_engine.so','libc++_shared.so')},
                source_sha256={str(p.relative_to(REPO)):sha256(p) for p in source_files},
                runner_source_sha256=sha256(ROOT / 'benchmark_text.cpp'))
    write_json(out / 'build.json', info)
    return info

"""The shared runner must preserve each model's existing prompt and device layout."""
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

REPO = Path(__file__).resolve().parents[3]
PROFILE = REPO / 'examples/x90_models/profiling'
MODELS = json.loads((PROFILE / 'models.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def profile_tool(tmp_path_factory):
    compiler = shutil.which('g++') or shutil.which('clang++')
    if not compiler:
        pytest.skip('requires a native C++ compiler')
    folder = tmp_path_factory.mktemp('profile-cpp')
    source = folder / 'profile.cpp'
    source.write_text('''#include "model_profile.h"
#include <iostream>
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto p = ModelProfile::Load(argv[1]);
    nlohmann::json result = {
        {"first", p.UserTurn("hello")},
        {"next", p.Followup(p.UserTurn("hello"), "answer", "next")},
        {"already_ended", p.Followup(p.UserTurn("hello"), "answer" + p.turn_end, "next")},
        {"tokenizer", p.tokenizer_type}, {"meta", p.meta_json}, {"stops", p.stop_strings}};
    std::cout << result.dump();
}
''', encoding='utf-8')
    binary = folder / 'profile'
    subprocess.run([compiler, '-std=c++17', '-Wall', '-Wextra', '-Werror', '-I' + str(PROFILE),
                    '-I' + str(REPO / 'executorch_npu/third_party/nlohmann_json/include'),
                    str(source), '-o', str(binary)], check=True, capture_output=True)
    return binary


@pytest.mark.parametrize('model,first,end,tokenizer,meta,stops', [
    ('gemma', '<|turn>user\nhello<turn|>\n<|turn>model\n', '<turn|>', 'BPE', 'model.json', ['<turn|>', '<eos>']),
    ('qwen3.5', '<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',
     '<|im_end|>', 'Qwen', 'runtime_model.json', ['<|im_end|>', '<|endoftext|>']),
])
def test_cpp_preserves_historical_model_contract(profile_tool, tmp_path, model, first, end, tokenizer, meta, stops):
    config = tmp_path / 'model-profile.json'
    config.write_text(json.dumps(dict(MODELS[model], id=model)), encoding='utf-8')
    result = subprocess.run([str(profile_tool), str(config)], check=True, capture_output=True, text=True)
    data = json.loads(result.stdout)
    assert data['first'] == first
    assert data['next'] == first + 'answer' + end + '\n' + first.replace('hello', 'next')
    assert data['already_ended'] == data['next']
    assert (data['tokenizer'], data['meta'], data['stops']) == (tokenizer, meta, stops)


@pytest.mark.skipif(shutil.which('sh') is None, reason='requires POSIX sh')
@pytest.mark.parametrize('model', ['gemma', 'qwen3.5'])
def test_same_device_script_resolves_both_layouts(tmp_path, model):
    deployment = tmp_path / 'model'
    artifact = deployment / MODELS[model]['model_subdir']
    artifact.mkdir(parents=True)
    (artifact / 'marker').write_text(model)
    job = deployment / 'job'
    job.mkdir()
    binary = tmp_path / 'profile-dialogue'
    binary.write_text('#!/bin/sh\ncat e2e/marker\nprintf "|%s" "$@"\n')
    with tarfile.open(job / 'binaries.tar', 'w') as archive:
        archive.add(binary, arcname='profile-dialogue')
    shutil.copyfile(PROFILE / 'run_device.sh', job / 'run_device.sh')
    shutil.copyfile(PROFILE / 'run_with_debug.sh', job / 'run_with_debug.sh')
    subprocess.run(['sh', str(job / 'run_device.sh'), '--no-debug', '24', 'smoke',
                    MODELS[model]['model_subdir']], check=True, capture_output=True)
    assert (job / 'done').read_text().strip() == '0'
    assert (job / 'memory.stdout').read_text() == model + '|memory|24|smoke|model-profile.json'

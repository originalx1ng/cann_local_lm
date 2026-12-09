#!/usr/bin/env bash
# Run in the optional Ubuntu build VM; shared folders are configured by vm/prepare.py.
set -eo pipefail
stage=${1:-all}
work="${BUILD_WORK:-$HOME/cann-model-build}"
src="$work/source"
shared=${SHARED_ROOT:-/mnt/hgfs}
assets="$shared/assets"
hf="$shared/model"
out="$work/e2e"
model_output="${MODEL_OUTPUT:-$shared/gemma-output}"
ascend="$work/Ascend"
venv="$src/torch_delegate/.venv"
mkdir -p "$work"

setup_source() {
    local mirror="${APT_MIRROR:-https://mirrors.aliyun.com/ubuntu}"
    if [[ -f "$assets/apt-repo/.pool-ready" ]]; then
        mirror="file:$assets/apt-repo"
    fi
    local apt_list="$work/ubuntu-${1:-install}.list"
    printf 'deb %s %s main universe\n' "$mirror" jammy "$mirror" jammy-updates "$mirror" jammy-security > "$apt_list"
    local apt_options=(-o "Dir::Etc::sourcelist=$apt_list" -o 'Dir::Etc::sourceparts=-' -o 'Acquire::Retries=2' -o 'Acquire::Languages=none')
    local packages=(build-essential cmake pkg-config git python3-dev python3-venv python3-pip libopenblas-dev libssl-dev patchelf unzip rsync ca-certificates)
    if [[ "$mirror" == file:* ]]; then
        mkdir -p "$work/apt-offline-lists/partial"
        apt_options+=(-o "Dir::State::lists=$work/apt-offline-lists" -o 'Acquire::By-Hash=false' -o 'Acquire::IndexTargets::deb::DEP-11::DefaultEnabled=false' -o 'Acquire::IndexTargets::deb::CNF::DefaultEnabled=false')
    fi
    sudo env DEBIAN_FRONTEND=noninteractive apt-get "${apt_options[@]}" update
    if [[ "${1:-}" == plan ]]; then
        sudo env DEBIAN_FRONTEND=noninteractive apt-get "${apt_options[@]}" --no-install-recommends --print-uris --yes install "${packages[@]}" > "$shared/output/apt-download-plan.tmp"
        mv "$shared/output/apt-download-plan.tmp" "$shared/output/apt-download-plan.txt"
        return
    fi
    sudo env DEBIAN_FRONTEND=noninteractive apt-get "${apt_options[@]}" --no-install-recommends install -y "${packages[@]}"
    local revision
    revision=$(git -c safe.directory="$shared/source" -C "$shared/source" rev-parse HEAD)
    if [[ -f "$src/.snapshot" && "$(cat "$src/.snapshot")" != "$revision" ]]; then
        echo "Source snapshot differs from repository HEAD; select a fresh BUILD_WORK directory." >&2
        return 1
    fi
    if [[ ! -f "$src/.snapshot" ]]; then
        mkdir -p "$src"
        git -c safe.directory="$shared/source" -C "$shared/source" archive HEAD | tar -xf - -C "$src"
        git -c safe.directory="$shared/source" -C "$shared/source" rev-parse HEAD > "$src/.snapshot"
    fi
}

setup_cann() {
    mkdir -p "$ascend"
    export PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple/}"
    export PIP_FIND_LINKS="$assets/pip-wheels"
    if ! python3 -m pip --version >/dev/null 2>&1; then
        local pip_wheels=("$assets"/pip-wheels/pip-*.whl)
        PYTHONPATH="${pip_wheels[0]}" python3 -m pip install --user --no-index --ignore-installed "${pip_wheels[0]}"
    fi
    export PATH="$HOME/.local/bin:$PATH"
    if [[ ! -f "$work/.toolkit" ]]; then
        bash "$assets/Ascend-cann-toolkit_9.3.0_linux-x86_64-mobile-station.run" --install --quiet --install-path="$ascend"
        touch "$work/.toolkit"
    fi
    if [[ ! -f "$work/.ops" ]]; then
        bash "$assets/Ascend-cann-kirinx90-ops_9.3.0_linux-x86_64.run" --install --quiet --install-path="$ascend"
        touch "$work/.ops"
    fi
    if [[ ! -e "$ascend/cann" ]]; then
        ln -s "$ascend/cann-9.3.0" "$ascend/cann"
    fi
    test -s "$ascend/cann/set_env.sh"
}

cann_env() {
    source "$ascend/cann/set_env.sh"
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0
    export SOC_VERSION=KirinX90
    export GE_EXTERNAL_WEIGHT=2
    export TORCH_DELEGATE_HOME="$src/torch_delegate"
    export CONVERTER_PYTHON="$venv/bin/python"
    export PROJECT_ROOT="$src"
}

build_tools() {
    cann_env
    cd "$src"
    export PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple/}"
    export PIP_DEFAULT_TIMEOUT=90
    if [[ -f "$assets/pip-wheels/.cp310-complete" ]]; then
        export PIP_FIND_LINKS="$assets/pip-wheels"
        export PIP_NO_INDEX=1
    fi
    # Build the two libraries used by the compiler. The makeself target is for .run distribution only.
    local third="$src/output/third_party"
    mkdir -p "$third/json" "$third/gtest"
    cp "$assets/json-3.11.3.tar.gz" "$third/json/"
    cp "$assets/googletest-1.14.0.tar.gz" "$third/gtest/"
    cmake -S "$src/cmake/third_party/build" -B "$src/build/third_party" \
        -DCMAKE_THIRD_PARTY_LIB_DIR="$third" -DCMAKE_BUILD_TYPE=Release -DBUILD_LIBTORCH_NPU=OFF
    cmake --build "$src/build/third_party" --target nlohmann_json_build gtest_build -j "$(nproc)"
    bash scripts/cann_lm_compile/build_cpp.sh --no-tests
    python3 -m venv "$venv"
    "$venv/bin/pip" install --upgrade pip setuptools wheel
    "$venv/bin/pip" install "$assets"/torch-2.9.0+cpu-cp310-cp310-manylinux_2_28_x86_64.whl
    "$venv/bin/pip" install -r "$src/torch_delegate/requirements.txt" \
        -r "$src/scripts/requirements-p1.txt" packaging cloudpickle 'transformers==5.14.1'
    (
        cd "$src/torch_delegate"
        source "$venv/bin/activate"
        bash build.sh --system_python --skip_third_party --cann_3rd_lib_path="$src/output/third_party"
        "$venv/bin/pip" install --no-deps output/package/torch_delegate-*.whl
    )
    mkdir -p "$work/wheels"
    unzip -oq "$assets"/torch_npu-2.9.0.post9-cp310-cp310-manylinux_2_28_x86_64.whl 'torch_npu/dynamo/torchair/*' -d "$work/wheels"
    site=$("$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
    cp -a "$work/wheels/torch_npu/dynamo/torchair" "$site/"
    "$venv/bin/pip" install --no-deps "$src/scripts/cann_lm_converter"
    (
        cd "$work"
        source "$src/scripts/cann_lm_compile/set_env.sh"
        "$venv/bin/python" -c 'import torch, torch_delegate, transformers; from transformers import Gemma4Config; from cann_local_lm.converter import cann_lm_converter; print("torch", torch.__version__, "transformers", transformers.__version__)'
    )
    test -x "$src/build/cann_lm_compile"
}

compile_model() {
    cann_env
    cd "$work"
    source "$src/scripts/cann_lm_compile/set_env.sh"
    export PATH="$venv/bin:$PATH"
    test "$(stat -c %s "$hf/model.safetensors")" = 10246621918
    mkdir -p "$out"
    if [[ ! -f "$out/.exported" ]]; then
        "$venv/bin/cllm-converter" --hf-path "$hf" --output-dir "$out" --mode prefill-decode --target-soc KirinX90
        for artifact in weight_info.json model.json tokenizer.json prefill_ep_json_with_ascend_ir.json decode_ep_json_with_ascend_ir.json; do
            test -s "$out/$artifact"
        done
        touch "$out/.exported"
    fi
    for part in prefill decode; do
        mkdir -p "$out/$part"
        if [[ ! -f "$out/$part/.compiled" ]]; then
            (cd "$out" && "$src/build/cann_lm_compile" "${part}_ep_json_with_ascend_ir.json" weight_info.json "$part/$part")
            test -s "$out/$part/$part.omc"
            test -n "$(find "$out/$part/weight" -type f -size +0c -print -quit)"
            touch "$out/$part/.compiled"
        fi
    done
    mkdir -p "$model_output/compiled"
    rsync -rL --partial --exclude='.*' "$out/" "$model_output/compiled/"
    du -sh "$model_output/compiled"
}

case "$stage" in
    apt-plan) APT_MIRROR="file:$assets/apt-repo" setup_source plan ;;
    source) setup_source ;;
    cann) setup_cann ;;
    tools) build_tools ;;
    model) compile_model ;;
    all) setup_source; setup_cann; build_tools; compile_model ;;
    *) echo "usage: $0 [source|cann|tools|model|all]" >&2; exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: export.sh CANN_TOOLKIT HF_MODEL NEW_OUTPUT_DIR" >&2
    exit 2
fi
toolkit=$(realpath "$1")
model=$(realpath "$2")
output=$(realpath -m "$3")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
test ! -e "$output"
set +u
source "$toolkit/set_env.sh"
export PROJECT_ROOT="$repo" TORCH_DELEGATE_HOME="$repo/torch_delegate"
export CONVERTER_PYTHON="${CONVERTER_PYTHON:-python3}" SOC_VERSION=KirinX90
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCH_DELEGATE_ENABLE_FALLBACK_CODEGEN=0
export LD_LIBRARY_PATH="$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
set -u
python_bin=$(command -v "$CONVERTER_PYTHON")
python_site=$("$python_bin" -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$repo/torch_delegate:$repo:$python_site${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
cd "$repo"
"$python_bin" -m cann_local_lm.converter.cann_lm_converter \
    --hf-path "$model" --output-dir "$output" --mode prefill-decode --target-soc KirinX90

#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "Usage: compile.sh CANN_TOOLKIT COMPILER EXPORTED_MODEL GDN_OPP SIMPLE_OPP" >&2
    exit 2
fi
toolkit=$(realpath "$1")
compiler=$(realpath "$2")
model=$(realpath "$3")
gdn=$(realpath "$4")
simple=$(realpath "$5")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
set +u
source "$toolkit/set_env.sh"
set -u
python_bin=$(command -v "${CONVERTER_PYTHON:-python3}")
python_site=$("$python_bin" -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export PATH="$(dirname "$python_bin"):$PATH"
export PYTHONPATH="$python_site${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$(dirname "$compiler"):$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export SOC_VERSION=KirinX90 GE_EXTERNAL_WEIGHT=2
export GE_MOBILE_WEIGHT_SHARE_OPS=MatMulV3,QuantBatchMatmulV4,RmsNorm
export GE_FUSION_SWITCH_FILE="$repo/cann_local_lm/converter/export/csrc/tools/fusion_autoub_off.cfg"
export ASCEND_CUSTOM_OPP_PATH="$gdn:$simple:$repo/cann_local_lm/converter/export/op_cpu${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export ASCEND_GE_PY_PASS_PATH="$repo/cann_local_lm/converter/export/op_pass"
export ASCEND_CACHE_PATH="$model/cache"
export ASCEND_SLOG_PRINT_TO_STDOUT=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
mkdir -p "$ASCEND_CACHE_PATH"
for phase in decode prefill; do
    test ! -e "$model/$phase"
    mkdir "$model/$phase"
    (
        cd "$model/$phase"
        "$compiler" "$model/${phase}_ep_json_with_ascend_ir.json" "$model/weight_info.json" "$phase" > build.log 2>&1
        test -s "$phase.omc"
        atc --mode=1 --om="$phase.omc" --json=om-dump.json > om-dump.log 2>&1
        "$python_bin" "$repo/examples/x90_models/qwen3_5/audit_omc.py" om-dump.json --report om-audit.json --model-config "$model/model.json"
    )
    echo "COMPILED $phase"
done

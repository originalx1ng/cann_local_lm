#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: check_contracts.sh CANN_TOOLKIT_PATH EXISTING_GDN_BUILD_DIR" >&2
    exit 2
fi
toolkit=$(realpath "$1")
build=$(realpath "$2")
# CANN's environment script references optional unset variables.
set +u
source "$toolkit/set_env.sh"
set -u
python_bin=${CONVERTER_PYTHON:-python3}
python_bin=$(command -v "$python_bin")
export PATH="$(dirname "$python_bin"):$PATH"
python_site=$("$python_bin" -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export PYTHONPATH="$python_site${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$python_bin" -c 'import numpy, tbe'

export ASCEND_CUSTOM_OPP_PATH="$build/build_out/packages/vendors/cann_local_lm_x90_gdn${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export ASCEND_SLOG_PRINT_TO_STDOUT=1
checks="$build/contract-checks"
# Refuse to reuse stale success/error evidence.
mkdir "$checks"
check_rejected() {
    local name=$1 tokens=$2 scale=$3
    mkdir "$checks/$name"
    if (cd "$checks/$name" && "$build/compile_gdn" "$PWD/invalid" "$tokens" "$scale") > "$checks/$name.log" 2>&1; then
        echo "Unexpectedly accepted $name" >&2
        exit 1
    fi
    if [[ -e "$checks/$name/invalid.omc" ]]; then
        echo "Unexpected model emitted for $name" >&2
        exit 1
    fi
    # An environment failure is not a shape/tiling rejection.
    grep -q "graph compilation status=" "$checks/$name.log"
    echo "Rejected unsupported contract: $name"
}
check_rejected tokens_2 2 0.08838834764831845
check_rejected nan_scale 1 nan

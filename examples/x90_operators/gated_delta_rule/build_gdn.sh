#!/usr/bin/env bash
set -euo pipefail
CANN_LM_DEBUG=${CANN_LM_DEBUG:-0}
case "$CANN_LM_DEBUG" in 0|1) ;; *) echo "CANN_LM_DEBUG must be 0 or 1" >&2; exit 2 ;; esac
if [[ $# != 2 ]]; then
    echo "Usage: build_gdn.sh CANN_TOOLKIT_PATH NEW_OUTPUT_DIR" >&2
    exit 2
fi
toolkit=$(realpath "$1")
output=$(realpath -m "$2")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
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
python3 "$repo/operators/x90/gated_delta_rule/prepare.py" --toolkit "$toolkit" --output "$output"
cd "$output"
cmake --preset default
cmake --build build_out -j "${BUILD_JOBS:-4}"
cmake --build build_out --target binary -j "${BUILD_JOBS:-4}"
cmake --install build_out
vendor="$output/build_out/packages/vendors/cann_local_lm_x90_gdn"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export ASCEND_SLOG_PRINT_TO_STDOUT=1
g++ -DCANN_LM_DEBUG="$CANN_LM_DEBUG" -std=c++17 -Wall -Wextra -Werror "$repo/examples/x90_operators/gated_delta_rule/compile_gdn.cpp" \
    -I "$toolkit/include" -I "$toolkit/include/external" -I "$vendor/op_proto/inc" \
    -L "$toolkit/lib64" -Wl,-rpath,"$toolkit/lib64" \
    -lge_compiler -lgraph -lgraph_base -lregister -o compile_gdn
for tokens in 1 64; do
    mkdir -p "graph/t$tokens"
    (cd "graph/t$tokens" && ../../compile_gdn "$PWD/x90_gdn_t$tokens" "$tokens" 0.08838834764831845)
    test -s "graph/t$tokens/x90_gdn_t$tokens.omc"
done
mkdir -p graph/zero_scale graph/no_g
(cd graph/zero_scale && ../../compile_gdn "$PWD/x90_gdn_zero_scale" 1 0)
(cd graph/no_g && ../../compile_gdn "$PWD/x90_gdn_no_g" 1 0.08838834764831845 no-g)
test -s graph/zero_scale/x90_gdn_zero_scale.omc
test -s graph/no_g/x90_gdn_no_g.omc
echo "GDN decode and prefill OMC compiled (device validation still required)"

#!/usr/bin/env bash
set -euo pipefail
CANN_LM_DEBUG=${CANN_LM_DEBUG:-0}
case "$CANN_LM_DEBUG" in 0|1) ;; *) echo "CANN_LM_DEBUG must be 0 or 1" >&2; exit 2 ;; esac
if [[ $# != 2 ]]; then
    echo "Usage: build_simple_ops.sh CANN_TOOLKIT_PATH NEW_OUTPUT_DIR" >&2
    exit 2
fi
toolkit=$(realpath "$1")
output=$(realpath -m "$2")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
test ! -e "$output"
mkdir -p "$output"
set +u
source "$toolkit/set_env.sh"
set -u
python_bin=$(command -v "${CONVERTER_PYTHON:-python3}")
export PATH="$(dirname "$python_bin"):$PATH"
python_site=$("$python_bin" -c "import sysconfig; print(sysconfig.get_path('purelib'))")
export PYTHONPATH="$repo/torch_delegate:$repo:$python_site${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$toolkit/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export PYTHONDONTWRITEBYTECODE=1
export ASCEND_SLOG_PRINT_TO_STDOUT=1
export ASCEND_CACHE_PATH="$output/cache"
mkdir -p "$ASCEND_CACHE_PATH"
export GE_FUSION_SWITCH_FILE="${GE_FUSION_SWITCH_FILE:-$repo/cann_local_lm/converter/export/csrc/tools/fusion_autoub_off.cfg}"
test -f "$GE_FUSION_SWITCH_FILE"
"$python_bin" "$repo/operators/x90/common/prepare_simple_ops.py" --toolkit "$toolkit" --output "$output/opp"
(
    cd "$output/opp"
    cmake --preset default
    cmake --build build_out -j "${BUILD_JOBS:-4}"
    cmake --build build_out --target binary -j "${BUILD_JOBS:-4}"
    cmake --install build_out
)
vendor="$output/opp/build_out/packages/vendors/cann_local_lm_x90_simple"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
"$python_bin" "$repo/examples/x90_operators/common/simple_ops_data.py" export --data "$output/package"
g++ -DCANN_LM_DEBUG="$CANN_LM_DEBUG" -std=c++17 -Wall -Wextra -Werror "$repo/examples/x90_operators/common/compile_graph.cpp" \
    -I "$toolkit/include" -I "$toolkit/include/external" -I "$vendor/op_proto/inc" \
    -L "$toolkit/lib64" -Wl,-rpath,"$toolkit/lib64" \
    -lge_compiler -lgraph -lgraph_base -lregister -o "$output/compile_graph"
failed=0
for graph in "$output"/package/*/model.pb; do
    directory=$(dirname "$graph")
    [[ $(basename "$directory") == ${CASE_FILTER:-*} ]] || continue
    if (cd "$directory" && "$output/compile_graph" "$graph" "$directory/model" > build.log 2>&1); then
        echo "PASS $(basename "$directory")"
    else
        echo "FAIL $(basename "$directory"): $directory/build.log"
        failed=1
    fi
done
exit "$failed"

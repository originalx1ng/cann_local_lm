#!/bin/sh
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
chmod u+x ./run_gdn
# Keep an independent directory for each suite invocation.
results=${1:-results}
if [ -e "$results" ]; then
    echo "Use a fresh result directory: $results" >&2
    exit 2
fi
mkdir -p "$results"
failed=0
run_case() {
    name=$1 model=$2 tokens=$3 steps=$4
    shift 4
    mkdir -p "$results/$name"
    set +e
    ./run_gdn "$model" "cases/$name" "$results/$name" "$tokens" "$steps" "$@" > "$results/$name/run.log" 2>&1
    status=$?
    set -e
    printf '%s\n' "$status" > "$results/$name/run.exit"
    cat "$results/$name/run.log"
    if [ "$status" -ne 0 ]; then failed=1; fi
}
run_case decode_zero_state x90_gdn_t1.omc 1 1
run_case decode_nonzero x90_gdn_t1.omc 1 1
run_case decode_chain x90_gdn_t1.omc 1 64
run_case prefill x90_gdn_t64.omc 64 1
run_case prefill_chain x90_gdn_t64.omc 64 2
run_case prefill_varying_lengths x90_gdn_t64.omc 64 5
run_case prefill_short x90_gdn_t64.omc 64 1
run_case empty x90_gdn_t1.omc 1 1
run_case zero_scale x90_gdn_zero_scale.omc 1 1
run_case no_g x90_gdn_no_g.omc 1 1
run_case gate_extremes x90_gdn_t1.omc 1 1
run_case prefill_decode x90_gdn_t1.omc 1 1 "$results/prefill/final_state.bin"
printf '%s\n' "$failed" > "$results/suite.exit"
exit "$failed"

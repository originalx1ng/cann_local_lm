#!/bin/sh
cd "$(dirname "$0")" || exit 2
mkdir started || exit 3
trap 'rc=$?; printf "%s\n" "$rc" >done.next; mv done.next done' EXIT
tar -xf binaries.tar || exit 4
chmod u+x benchmark-text || exit 4
case "$1" in .|e2e) ;; *) exit 5 ;; esac
export LD_LIBRARY_PATH="$PWD:$PWD/.."
unset CANN_LM_PERF_TRACE CANN_LM_MEMORY_TRACE CANN_LM_MEMORY_QUERY_WEIGHTS
unset CANN_LM_DEBUG_DUMP_TENSORS CANN_LM_DEBUG_DUMP_KV CANN_LM_DEBUG_DUMP_DIR
if [ "$2" = memory ]; then
    export CANN_LM_PERF_TRACE="$PWD/engine-events.csv"
    export CANN_LM_MEMORY_TRACE="$PWD/engine-memory.csv"
fi
./benchmark-text cases.json "../$1" . >runner.stdout 2>runner.stderr

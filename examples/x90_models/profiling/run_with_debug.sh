#!/bin/sh
# Runtime selection cannot turn tracing back on in a CANN_LM_DEBUG=0 library.
debug=${CANN_LM_DEBUG:-0}
while [ "$#" -gt 0 ]; do
    case "$1" in
        --debug) debug=1; shift ;;
        --no-debug) debug=0; shift ;;
        --) shift; break ;;
        *) echo "Usage: $0 [--debug|--no-debug] -- COMMAND [ARGS...]" >&2; exit 2 ;;
    esac
done
case "$debug" in 0|1) ;; *) echo 'CANN_LM_DEBUG must be 0 or 1' >&2; exit 2 ;; esac
[ "$#" -gt 0 ] || { echo 'Missing command' >&2; exit 2; }
unset CANN_LM_PERF_TRACE CANN_LM_MEMORY_TRACE CANN_LM_MEMORY_QUERY_WEIGHTS
unset CANN_LM_DEBUG_DUMP_TENSORS CANN_LM_DEBUG_DUMP_KV CANN_LM_DEBUG_DUMP_DIR
if [ "$debug" = 1 ]; then
    # Check the library that this wrapper puts first on the loader search path.
    # OHOS toybox grep can miss strings past embedded NULs in an ELF.
    if ! strings ./libcann_lm_engine.so | grep -q '^CANN_LM_PERF_TRACE$'; then
        echo 'Debug tracing unavailable: rebuild the engine with -DCANN_LM_DEBUG=ON and deploy it.' >&2
        exit 2
    fi
    out=${CANN_LM_DEBUG_OUTPUT_DIR:-"$PWD/debug"}
    mkdir -p "$out" || exit 2
    export CANN_LM_PERF_TRACE="$out/events.csv"
    export CANN_LM_MEMORY_TRACE="$out/memory.csv"
    # Tensor payload dumps are opt-in separately; they perturb inference timing.
    if [ "${CANN_LM_DUMP_TENSORS:-0}" = 1 ]; then
        export CANN_LM_DEBUG_DUMP_TENSORS=1
        export CANN_LM_DEBUG_DUMP_DIR="$out"
    fi
fi
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$@"

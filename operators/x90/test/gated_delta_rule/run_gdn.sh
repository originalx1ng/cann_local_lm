#!/bin/sh
set -eu
cd "$(dirname "$0")"
chmod u+x ./run_gdn
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p results
set +e
./run_gdn "$@" > results/run.log 2>&1
status=$?
set -e
printf '%s\n' "$status" > results/run.exit
cat results/run.log
exit "$status"

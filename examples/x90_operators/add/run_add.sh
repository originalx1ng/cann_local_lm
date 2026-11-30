#!/bin/sh
set -eu
cd "$(dirname "$0")"
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
chmod u+x ./run_add
# Execute from a device/application environment authorized to run this binary.
# A shell launch failure is not a kernel precision result.
set +e
./run_add x90_add.omc x.bin y.bin output.bin > run.log 2>&1
status=$?
set -e
printf '%s\n' "$status" > run.exit
cat run.log
exit "$status"

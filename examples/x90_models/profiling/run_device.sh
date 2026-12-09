#!/bin/sh
cd "$(dirname "$0")" || exit 2
mkdir started || exit 3
# Publish failures too, so the host does not wait for a missing done marker.
trap 'rc=$?; printf "%s\n" "$rc" >done' EXIT
tar -xf binaries.tar || exit 4
chmod u+x profile-dialogue || exit 4
# The host validates this profile-relative model subdirectory before deployment.
case "$4" in .|e2e) ;; *) exit 5 ;; esac
ln -s "../$4" e2e || exit 5
export LD_LIBRARY_PATH="$PWD:$PWD/.."
export CANN_LM_DEBUG_OUTPUT_DIR="$PWD"
sh ./run_with_debug.sh "$1" -- ./profile-dialogue memory "$2" "$3" model-profile.json >memory.stdout 2>memory.stderr
rc=$?
# Preserve historical analyzer filenames.
if [ -f events.csv ]; then mv events.csv memory-events.csv; fi
if [ -f memory.csv ]; then mv memory.csv memory-memory.csv; fi
exit "$rc"

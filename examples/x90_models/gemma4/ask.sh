#!/bin/sh
cd "$(dirname "$0")" || exit 2
export LD_LIBRARY_PATH="$PWD${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec ./gemma-ask "$@"

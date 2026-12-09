#!/bin/sh
# Keep one output descriptor open; avoid per-sample directories/small files.
cd "$1" || exit 2
interval_ms=${2:-250}
probe=${3:-0}
duration_ms=${4:-1200000}
case "$interval_ms" in 100|250|500|1000) ;; *) exit 2;; esac
case "$probe" in ''|*[!0-9]*) exit 2;; esac
case "$duration_ms" in ''|*[!0-9]*) exit 2;; esac
[ ! -e driver-samples.raw ] || exit 3
cat /sys/kernel/debug/dma_buf/bufinfo >dma_before.txt 2>&1
exec 3>driver-samples.raw
read origin rest </proc/uptime
printf '%s\n' "$origin" >sampler.ready
tick=0
count=0
post=0
skipped=0
max_ticks=$((duration_ms / interval_ms))
post_ticks=$((3000 / interval_ms))
pid=0
[ "$probe" -gt 0 ] && pid=$$
while [ "$tick" -lt "$max_ticks" ]; do
    [ ! -f sampler.stop ] || exit 9
    read begin rest </proc/uptime
    if [ "$pid" -eq 0 ] && [ -r memory.pid ]; then
        read pid <memory.pid
        case "$pid" in ''|*[!0-9]*) exit 5;; esac
    fi
    {
        printf '@@SAMPLE\t%d\t%s\t%d\n' "$count" "$begin" "$pid"
        if [ "$pid" -gt 0 ]; then
            printf '@@PSS\n'
            cat "/proc/$pid/smaps_rollup" 2>&1
        fi
        read dma_begin rest </proc/uptime
        printf '@@DMA\t%s\n' "$dma_begin"
        cat /sys/kernel/debug/dma_buf/bufinfo 2>&1
        read end rest </proc/uptime
        printf '@@END\t%s\n' "$end"
    } >&3
    count=$((count + 1))
    if [ "$probe" -gt 0 ] && [ "$count" -ge "$probe" ]; then break; fi
    if [ -f done ]; then
        post=$((post + 1))
        if [ "$post" -ge "$post_ticks" ]; then break; fi
    fi
    read current rest </proc/uptime
    # Skip expired deadlines instead of producing catch-up bursts.
    set -- $(awk -v origin="$origin" -v tick="$tick" -v ms="$interval_ms" -v current="$current" 'BEGIN {n=tick+1; if (origin+n*ms/1000<=current) n=int((current-origin)*1000/ms)+1; d=origin+n*ms/1000-current; printf "%d %.3f", n, d}')
    [ "$#" -eq 2 ] || exit 6
    skipped=$((skipped + $1 - tick - 1))
    tick=$1
    sleep "$2" || exit 7
done
exec 3>&-
if [ "$probe" -eq 0 ] && [ ! -f done ]; then exit 8; fi
cat /sys/kernel/debug/dma_buf/bufinfo >dma_after.txt 2>&1
printf '{"samples":%d,"interval_ms":%d,"skipped_deadlines":%d,"backend":"shell-stream"}\n' "$count" "$interval_ms" "$skipped" >sampler-stats.json
printf '%s\n' "$count" >sampler.done

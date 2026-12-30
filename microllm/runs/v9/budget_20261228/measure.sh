#!/usr/bin/env bash
# From microllm, pass a fresh destination for a repeat.
set -euo pipefail
out=${1:?supply a new output directory}
mkdir -- "$out"
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
d=runs/v9
exe=$d/build/stream
{
    date -u
    grep -m1 'model name' /proc/cpuinfo
    cat /sys/devices/system/cpu/cpu3/cpufreq/scaling_governor
    cat /sys/class/power_supply/ADP1/online
} >"$out/host.txt"
sha256sum "$exe" v9/{stream.c,engine.h,depth.h,period.h,hot.h} runs/v8/data/val.bin \
    "$d"/scale/norm_{31337,44321}.f16 "$d"/model/128000.fm \
    "$d"/scores/graph_all_128000_bare_norm_{31337,44321}.rates \
    "$d"/orbits_norm_{31337,44321}.csv ../evidence/v9/decode-budget-protocol.md \
    "$0" >"$out/inputs.sha256"
for seed in 31337 44321; do
    order=(raw ring ring raw)
    if [[ $seed == 44321 ]]; then order=(ring raw raw ring); fi
    for idx in 0 1 2 3; do
        arm=${order[idx]}
        file=$out/${seed}_${idx}_$arm.csv
        echo "$(date -u +%T) $file"
        taskset -c 3 "$exe" bench all 128000 bare "norm_$seed" 8192 32 "$arm" > "$file.tmp"
        test "$(wc -l <"$file.tmp")" -eq 129
        mv "$file.tmp" "$file"
    done
done
sha256sum -c --quiet "$out/inputs.sha256"
sha256sum "$out"/*.csv >"$out/outputs.sha256"
date -u >>"$out/host.txt"

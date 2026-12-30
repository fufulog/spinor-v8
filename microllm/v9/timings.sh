#!/usr/bin/env bash
# A single, finite, balanced batch-one test with exact trajectory checks.
# Run from microllm after training workers have exited.
set -euo pipefail
export OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=1
d=runs/v9
old=$d/audit/streamA/stream
new=$d/audit/streamB/stream
test -x "$new" && test -x "$old"
n=8192
r=9
dir=$d/latency
mkdir -p "$dir"
# Alternate the two orders to reduce confounding by power state.
for kind in AB BA;do
    for i in 0 1;do
        v=${kind:i:1}
        exe=$old
        if [[ $v == B ]];then exe=$new;fi
        csv=$dir/$kind$v.csv
        test ! -e "$csv"
        taskset -c 3 "$exe" bench all 128000 bare norm_31337 "$n" "$r" >"$csv.tmp"
        mv "$csv.tmp" "$csv"
    done
    diff -u <(cut -d, -f1-4,7-9 "$dir/${kind}A.csv") <(cut -d, -f1-4,7-9 "$dir/${kind}B.csv")
done
date -u

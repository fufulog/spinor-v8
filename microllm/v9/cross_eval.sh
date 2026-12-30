#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
d=runs/v9
b=$d/build
for k in "$@";do
    [[ "$k" == 50 || "$k" == 100 ]]
    a=()
    for seed in 31337 44321;do
        id=cross${k}_norm_${seed}
        sha256sum -c --quiet "$d/train/$id.sha256"
        a+=(run_"$id")
    done
    log=$d/logs/cross${k}_eval.log
    "$b/measure" 128000 fit "${a[@]}" >"$log"
    for mode in live all;do
        "$b/compare" "$mode" 128000 fit bare "${a[@]}" >>"$log"
    done
    grep 'val parent=' "$log"
done

#!/usr/bin/env bash
set -euo pipefail
name=$1; tr=$2; shift 2; p=${PARENT:-m3}; seed=${SEED:-42}
out=runs/written/dev
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
for i in "$@"; do
    d=$out/$name-$p-$i-$seed-$tr
    $out/$name-score "$p" train $seed "$i" "$tr" "$d.bin" "$d.train.csv" "runs/written/index/src$STRIDE.train.bin"
    for lr in ${RATES:-.002}; do
        $out/$name-score "$p" val $seed "$i" "$lr" "$d.bin" "$d.val$lr.csv" "runs/written/index/src$STRIDE.val.bin"
    done
done

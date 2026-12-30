#!/usr/bin/env bash
set -eo pipefail
export OMP_NUM_THREADS=4
d=runs/loop/dev/one
b=$d/score
trial() {
 local name=$1 steps=$2 mask=$3
 "$b" m3 train 42 "$steps" "$mask" .003 3 0 "$d/$name.bin" "$d/$name.train.csv"
 "$b" m3 val 42 "$steps" "$mask" .001 0 0 "$d/$name.bin" "$d/$name.val.csv"
}
trial calibrate 24 0
trial byte 24 15
trial nodynamic 24 3071
trial literal 24 1365
STEPS=0 bash loop/recall.sh train val
trial off 0 4095
STEPS=4 bash loop/recall.sh train val
trial four 4 4095

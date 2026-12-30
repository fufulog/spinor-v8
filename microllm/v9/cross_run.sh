#!/usr/bin/env bash
# Frozen, sequential training. Intrabatch OpenMP only.
set -euo pipefail
export OMP_NUM_THREADS=12 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
d=runs/v9
b=$d/build
sha256sum -c --quiet $d/{cohort,trainedA,halves,crossA}.sha256
mkdir -p $d/train
if (( $# == 0 )); then set -- 0:31337 50:31337 50:44321 100:44321 100:31337; fi
for spec in "$@";do
    case "$spec" in 0:31337|50:31337|50:44321|100:31337|100:44321) ;; *) echo "unplanned arm" >&2; exit 2;; esac
    seed=${spec#*:}
    frac=${spec%:*}
    key=cross${frac}_norm_${seed}
    p=$d/train/$key
    if [[ -e $p.f16 || -e $p.f32 ]];then
        sha256sum -c --quiet "$p.sha256"
    else
        "$b/cross" norm "$seed" "$frac" "$p" >"$p.log"
        sha256sum "$p.f16" "$p.f32" "$p.val.csv" >"$p.sha256"
    fi
    tail -2 "$p.log"
    if [[ $frac == 0 ]];then
        cmp "$p.f32" "$d/scale/norm_$seed.f32"
        cmp "$p.f16" "$d/scale/norm_$seed.f16"
    fi
done

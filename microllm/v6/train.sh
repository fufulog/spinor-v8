#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
arm=${1:-v6_ridge_5m}
tag=${2:-$arm}
batch=${3:-8}
steps=${4:-1500}
data=${5:-blood_v3}
seed=${6:-0}
prec=${7:-fp16}
[[ "$data" =~ ^blood(_v[2345]|_curr)?$ ]] || { echo 'Unknown Blood pack.' >&2; exit 2; }
[[ "$arm" =~ ^(v[67]_[a-z0-9_]+|v5_w1024_champ)$ && "$tag" =~ ^[a-z0-9_]+$ ]]
[[ $batch =~ ^(1|2|4|8|16)$ && $steps =~ ^[1-9][0-9]*$ && $seed =~ ^[0-9]+$ && "$prec" =~ ^(fp16|bf16)$ ]]
dest=runs/v6/$tag
ckpt=ckpts/blood_$tag.bin
mkdir -p runs/v6 ckpts
[[ ! -e "$ckpt" && ! -e "$dest" ]] || { echo "Existing job $tag. Use a fresh tag." >&2; exit 2; }
if [[ "$data" == blood_v5 ]]; then
    make -s -f v6/Makefile corpus
fi
make -C src engine_v2
mkdir "$dest"
cmd=(./src/engine_v2 bench --big --arm "$arm" --batch "$batch" --grad-accum "$((16 / batch))" --seq 1024 --steps "$steps" --seed "$seed" --opt muon --muon-lr 0.03 --lr 0.003 --sched wsd --dataset "$data" --"$prec" --save "$ckpt" --out "$dest/run.jsonl" --samples "$dest/sample.txt")
{ date -u; printf '%q ' "${cmd[@]}"; echo; sha256sum src/{engine_v2.c,kernels_v2.cu,gpu_rt.h,engine_v2}; nvidia-smi --query-gpu=name,driver_version,memory.free,power.limit --format=csv; } >"$dest/start.txt"
"${cmd[@]}" 2>&1 | tee "$dest/train.log" | while IFS= read -r line; do
    if [[ "$line" =~ step[[:space:]]+([0-9]+)/ ]]; then step=${BASH_REMATCH[1]}; fi
    # The next publication replaces the inode atomically. Keep generated
    # samples in the local log only.
    if [[ "$line" == *"[ckpt] saved "*" -> $ckpt" && -n ${step:-} && $step -lt $steps ]]; then
        ln "$ckpt" "$dest/step$step.bin" || cp --reflink=auto "$ckpt" "$dest/step$step.bin"
        sha256sum "$dest/step$step.bin" >>"$dest/partial.sha256"
    fi
    if [[ "$line" == "==>"* ]]; then printf '%s\n' "$line"; quiet=1
    elif [[ -z ${quiet:-} ]]; then printf '%s\n' "$line"; fi
done
test -s "$dest/run.jsonl" && test -s "$ckpt"
sha256sum "$ckpt" "$dest/run.jsonl" >"$dest/final.sha256"
date -u >>"$dest/train.log"

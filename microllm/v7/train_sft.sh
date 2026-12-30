#!/usr/bin/env bash
# Controlled pure-primitive body-only prompt-masked SFT runner.
# NEVER modifies the source base checkpoint. Saves intermediate step snapshots.
set -euo pipefail
cd "$(dirname "$0")/.."

arm=${1:-v7_6l_base_8m}
tag=${2:-v7_6l_prim_sft}
load_ckpt=${3:-ckpts/blood_v7_6l_10k.bin}
steps=${4:-400}
data=${5:-blood_prim_sft}
lr=${6:-0.00015}
muon_lr=${7:-0.0015}
seed=${8:-0}

test -s "$load_ckpt" || { echo "Missing base checkpoint $load_ckpt" >&2; exit 2; }
dest=runs/v6/$tag
ckpt=ckpts/blood_$tag.bin
mkdir -p runs/v6 ckpts
[[ ! -e "$ckpt" && ! -e "$dest" ]] || { echo "Existing job $tag. Use a fresh tag." >&2; exit 2; }
make -C src engine_v2
mkdir "$dest"

cmd=(./src/engine_v2 bench --big --arm "$arm" --load "$load_ckpt" --batch 8 --grad-accum 2 --seq 1024 --steps "$steps" --seed "$seed" --opt muon --muon-lr "$muon_lr" --lr "$lr" --sched wsd --dataset "$data" --fp16 --save "$ckpt" --out "$dest/run.jsonl" --samples "$dest/sample.txt")
{ date -u; printf '%q ' "${cmd[@]}"; echo; sha256sum "$load_ckpt" src/{engine_v2.c,kernels_v2.cu,engine_v2}; } >"$dest/start.txt"

"${cmd[@]}" 2>&1 | tee "$dest/train.log" | while IFS= read -r line; do
    if [[ "$line" =~ step[[:space:]]+([0-9]+)/ ]]; then step=${BASH_REMATCH[1]}; fi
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

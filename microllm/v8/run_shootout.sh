#!/usr/bin/env bash
set -euo pipefail
cd /home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm

OUT_DIR="runs/v8/shootout_800"
mkdir -p "$OUT_DIR"
BIN="./runs/v8/build/engine_v8"
JSONL="$OUT_DIR/shootout.jsonl"

# Preserve already-completed 800-step v7_6l_base_8m control (identical seed=80, steps=800)
head -n 1 runs/v8/shootout/shootout.jsonl > "$JSONL"
mkdir -p "$OUT_DIR/v7_6l_base_8m"
cp -f runs/v8/shootout/v7_6l_base_8m/model.bin "$OUT_DIR/v7_6l_base_8m/model.bin"
cp -f runs/v8/shootout/v7_6l_base_8m/train.log "$OUT_DIR/v7_6l_base_8m/train.log"

run_arm() {
  local arm="$1" B="$2" GA="$3" steps="$4" lr="$5" mlr="$6"
  echo "================================================================"
  echo "[SHOOTOUT-800] arm=$arm B=$B GA=$GA steps=$steps lr=$lr mlr=$mlr $(date '+%H:%M:%S')"
  nvidia-smi --query-gpu=temperature.gpu,power.draw,memory.used --format=csv,noheader
  mkdir -p "$OUT_DIR/$arm"
  "$BIN" bench \
    --arm "$arm" --dataset blood_v5 --seed 80 \
    --batch "$B" --grad-accum "$GA" --seq 1024 --steps "$steps" \
    --fp16 --opt muon --sched wsd --lr "$lr" --muon-lr "$mlr" \
    --log-every 100 --save-every "$steps" \
    --save "$OUT_DIR/$arm/model.bin" \
    --samples "$OUT_DIR/$arm/samples.txt" \
    --out "$JSONL" \
    2>&1 | tee "$OUT_DIR/$arm/train.log"
  python3 v8/audit_spectral_clue3.py "$arm" "$OUT_DIR/$arm/model.bin"
}

# Exact iso-token (800 steps = 13.11M bytes, well past the step ~350-500 induction phase transition)
# 4 orthogonal V8 arms covering depth vs width+BigFFN and n-gram size (0 vs 65K vs 262K):
run_arm v8_12l_d256_ng65k     4 4 800 3e-3   3e-2
run_arm v8_8l_d384_f896_ng65k 4 4 800 2.5e-3 2.5e-2
run_arm v8_8l_d384_ng0        4 4 800 2.5e-3 2.5e-2
run_arm v8_8l_d384_ng262k     4 4 800 2.5e-3 2.5e-2

echo "================================================================"
echo "[SHOOTOUT-800 COMPLETE] $(date '+%H:%M:%S')"
cat "$JSONL"

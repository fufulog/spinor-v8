#!/usr/bin/env bash
# Locked evaluation suite for Direction 2 (Pure-Primitive Prompt-Masked SFT).
# Strictly separates:
#   1. Locked 3-seed (42/43/44 = 432 draws/arm) 18-task Blood compiler benchmark
#   2. Equal-budget N=32 Test-Time Compute (unguided_32 vs repair_16+16)
#   3. Honest general Blood BPB drift check on blood_val.bin (4096 full)
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

if [ $# -lt 2 ]; then
    echo "Usage: bash v7/eval_sft.sh CKPT OUT_DIR [BASE_VAL_CSV]" >&2
    exit 1
fi
CKPT="$1"
DIR="$2"
BASE_VAL="${3:-runs/v6/v7_6l_10k/val.csv}"
BIN=runs/v6/build

test -s "$CKPT" || { echo "Missing $CKPT" >&2; exit 2; }
mkdir -p "$DIR"
make -s -f v6/Makefile research

echo "=== 1. STREAMING PARITY CHECK ==="
"$BIN/stream_check" "$CKPT" | tee "$DIR/stream_check.log"

echo "=== 2. LOCKED 3-SEED (42/43/44) 18-TASK BLOOD COMPILER BENCHMARK ==="
bash v6/eval_code_3seed.sh "$CKPT" "$DIR" 8 | tee "$DIR/code_3seed.log"

echo "=== 3. EQUAL-BUDGET N=32 COMPILER-IN-THE-LOOP REPAIR (SEED 42) ==="
python3 v7/code_repair.py "$CKPT" "$DIR/code_repair_s42" 42 | tee "$DIR/code_repair_s42.log"

echo "=== 4. HONEST GENERAL BLOOD VAL BPB DRIFT CHECK (SEPARATE FROM CODING) ==="
"$BIN/score" "$CKPT" val "$DIR/val.csv" 4096 full | tee "$DIR/score_val.log"
if [ -s "$BASE_VAL" ]; then
    node v6/report.mjs val "$DIR/val_drift.csv" base.native \
        base="$BASE_VAL" \
        sft="$DIR/val.csv" | tee "$DIR/val_drift.log"
fi

echo "=== SFT EVALUATION COMPLETE: $DIR ==="
date -u

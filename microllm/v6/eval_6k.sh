#!/usr/bin/env bash
# Locked end-to-end evaluation pipeline for Spinor V6 6,000-step flagship
# (ckpts/blood_v6_ridge_6k.bin), strictly following evidence/v6/transfer_protocol.md:
# Phase 1: Validation invariants & RLS vs PCG check (must pass before opening test)
# Phase 2: Locked test BPB, 48-doc x 3-rep streaming decode, 64-doc cold swap
# Phase 3: Embedded algorithm tests (Woodbury split-span & cross-file pkg merge,
#          separate 18-task Blood spec-to-code compiler benchmark)
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

CKPT=ckpts/blood_v6_ridge_6k.bin
DIR=runs/v6/v6_ridge_6k
BIN=runs/v6/build

test -s "$CKPT" || { echo "Missing $CKPT" >&2; exit 2; }
make -s -f v6/Makefile research

echo "=== PHASE 1: VALIDATION INVARIANTS & EQUIVALENCE ==="
"$BIN/validate" "$CKPT" | tee "$DIR/validate.log"
"$BIN/stream_check" "$CKPT" | tee "$DIR/stream_check.log"
"$BIN/score" "$CKPT" val "$DIR/val.csv" 4096 full | tee "$DIR/score_val.log"
node v6/report.mjs val "$DIR/val_compare.csv" v5.native \
    v5=runs/v6/v5_fp16/val.csv \
    v6_noholo=runs/v6/v6_noholo_5m/val.csv \
    v6_1500=runs/v6/v6_ridge_5m/val.csv \
    v6_6k="$DIR/val.csv" | tee "$DIR/val_compare.log"
"$BIN/decode" "$CKPT" val "$DIR/decode_val_rls.csv" 16 1 1 3 | tee "$DIR/decode_val_rls.log"
"$BIN/decode" "$CKPT" val "$DIR/decode_val_pcg2.csv" 16 1 12 3 | tee "$DIR/decode_val_pcg2.log"
"$BIN/decode" "$CKPT" val "$DIR/decode_val_pcg4.csv" 16 1 14 3 | tee "$DIR/decode_val_pcg4.log"
"$BIN/shards" "$CKPT" val "$DIR/shards_val.csv" 64 | tee "$DIR/shards_val.log"
node v6/measure.mjs "$DIR/shards_val.csv" | tee "$DIR/shards_val.summary.log"

echo "=== PHASE 2: LOCKED TEST EVALUATIONS (PROTOCOL-SEALED) ==="
test -e runs/v6/v5_fp16/test.csv || "$BIN/score" ckpts/blood_v5_fp16.bin test runs/v6/v5_fp16/test.csv 4096 native | tee runs/v6/v5_fp16/score_test.log
test -e runs/v6/v6_noholo_5m/test.csv || "$BIN/score" ckpts/blood_v6_noholo_5m.bin test runs/v6/v6_noholo_5m/test.csv 4096 native | tee runs/v6/v6_noholo_5m/score_test.log
test -e runs/v6/v6_ridge_5m/test.csv || "$BIN/score" ckpts/blood_v6_ridge_5m.bin test runs/v6/v6_ridge_5m/test.csv 4096 full | tee runs/v6/v6_ridge_5m/score_test.log
"$BIN/score" "$CKPT" test "$DIR/test.csv" 4096 full | tee "$DIR/score_test.log"
node v6/report.mjs test "$DIR/test_compare.csv" v5.native \
    v5=runs/v6/v5_fp16/test.csv \
    v6_noholo=runs/v6/v6_noholo_5m/test.csv \
    v6_1500=runs/v6/v6_ridge_5m/test.csv \
    v6_6k="$DIR/test.csv" | tee "$DIR/test_compare.log"

"$BIN/decode" "$CKPT" test "$DIR/decode_test.csv" 48 3 1 3 | tee "$DIR/decode_test.log"
node v6/measure.mjs "$DIR/decode_test.csv" | tee "$DIR/decode_test.summary.log"

"$BIN/shards" "$CKPT" test "$DIR/shards_test.csv" 64 | tee "$DIR/shards_test.log"
node v6/measure.mjs "$DIR/shards_test.csv" | tee "$DIR/shards_test.summary.log"

echo "=== PHASE 3: EMBEDDED ALGORITHMS (WOODBURY MERGE & SEPARATE CODE SUITE) ==="
"$BIN/pkg_shards" split "$CKPT" val  "$DIR/split_val.csv"  64  | tee "$DIR/split_val.log"
"$BIN/pkg_shards" pkg   "$CKPT" val  "$DIR/pkg_val.csv"    256 | tee "$DIR/pkg_val.log"
"$BIN/pkg_shards" split "$CKPT" test "$DIR/split_test.csv" 64  | tee "$DIR/split_test.log"
"$BIN/pkg_shards" pkg   "$CKPT" test "$DIR/pkg_test.csv"   256 | tee "$DIR/pkg_test.log"

bash v6/eval_code.sh "$CKPT" "$DIR/code_seed42" 42 8 | tee "$DIR/code_seed42.log"

echo "=== ALL V6 6K EVALUATIONS COMPLETE ==="
date -u

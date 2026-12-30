#!/usr/bin/env bash
# Reproduce the isolated flat-attention tail ablation (signed: DeepSeek).
set -euo pipefail
cd "$(dirname "$0")/../.."
bin=runs/tail/build/tail_ablation
corpus=data/blood_val.bin
base=(--corpus "$corpus" --docs 16 --len 4096 --draws 16)

mkdir -p runs/tail/s64 runs/tail/s256
"$bin" --check | tee runs/tail/check.txt
"$bin" "${base[@]}" --out runs/tail --samples 16 > runs/tail/run.log
"$bin" "${base[@]}" --out runs/tail/s64 --samples 64 > runs/tail/s64/run.log
"$bin" "${base[@]}" --out runs/tail/s256 --samples 256 > runs/tail/s256/run.log
python3 probes/tail/analyze.py runs/tail > /dev/null

# Determinism check: rerun the primary configuration and compare every data output.
mkdir -p /tmp/opencode
tmp=$(mktemp -d /tmp/opencode/tail-verify.XXXXXX)
trap 'rm -rf "$tmp"' EXIT
"$bin" "${base[@]}" --out "$tmp" --samples 16 > "$tmp/run.log"
for f in summary.txt metrics.csv per_doc.csv per_query.csv; do
    cmp "runs/tail/$f" "$tmp/$f"
done
echo "determinism: primary outputs reproduced byte-for-byte"

sha256sum \
    probes/tail/tail_ablation.c probes/tail/Makefile probes/tail/run.sh probes/tail/analyze.py \
    data/blood_val.bin runs/tail/build/tail_ablation \
    runs/tail/check.txt runs/tail/run.log \
    runs/tail/summary.txt runs/tail/metrics.csv runs/tail/per_doc.csv runs/tail/per_query.csv \
    runs/tail/analysis.txt runs/tail/by_M.csv \
    runs/tail/s64/run.log runs/tail/s64/summary.txt runs/tail/s64/metrics.csv \
    runs/tail/s64/per_doc.csv runs/tail/s64/per_query.csv \
    runs/tail/s256/run.log runs/tail/s256/summary.txt runs/tail/s256/metrics.csv \
    runs/tail/s256/per_doc.csv runs/tail/s256/per_query.csv \
    > runs/tail/final.sha256
echo "wrote runs/tail/final.sha256"

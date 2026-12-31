#!/usr/bin/env bash
# Turnkey GPU Shootout Runner for Spinor-V8 SLT P0 + P1-A + P1-B + P1-C
# Protocol: 800 steps (13.11M bytes), seed=80, B=4, GA=4, T=1024, FP16, Muon, WSD, lr=3e-3
# Dataset: certified blood_v6 (blood_train_v6.bin only, zero eval leakage) + locked blood_test.bin
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MICRO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MICRO_DIR/.." && pwd)"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/evidence/v8/runs/slt_shootout}"
DATASET="${DATASET:-blood_v6}"
STEPS="${STEPS:-800}"
SEED="${SEED:-80}"
BATCH="${BATCH:-4}"
GA="${GA:-4}"
SEQ="${SEQ:-1024}"
LR="${LR:-3e-3}"

mkdir -p "$OUT_DIR"
JSONL="$OUT_DIR/shootout.jsonl"
BIN="$MICRO_DIR/runs/v8/build/engine_v8"

echo "================================================================"
echo "[SLT PHASE 1] Host Unit Tests, NVRTC PTX Check & Live GPU Gradcheck"
echo "================================================================"
make -C "$MICRO_DIR" -f v8/Makefile check-slt-p0 check-slt-p1

for arm in \
  v8_12l_d256_f896_ng65k \
  v8_12l_naive_gqa \
  v8_12l_chiral_gqa \
  v8_12l_spin_bilin \
  v8_12l_chiral_spin_bilin \
  v8_huginn_1_3r4_1
do
  echo "[VERIFY GPU] --arm $arm"
  "$BIN" verify --micro-dir "$MICRO_DIR" --arm "$arm"
done

run_slt_arm() {
  local tag="$1"
  local arm="$2"
  shift 2
  local run_dir="$OUT_DIR/$tag"
  mkdir -p "$run_dir"
  if [[ -f "$run_dir/model.bin" && "${FORCE_RERUN:-0}" != "1" ]]; then
    echo "[SKIP] $tag ($run_dir/model.bin already exists; set FORCE_RERUN=1 to rerun)"
    return 0
  fi
  echo "================================================================"
  echo "[SLT SHOOTOUT] tag=$tag arm=$arm steps=$STEPS $(date '+%Y-%m-%d %H:%M:%S')"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,temperature.gpu,power.draw,memory.used --format=csv,noheader || true
  fi
  "$BIN" bench \
    --micro-dir "$MICRO_DIR" \
    --arm "$arm" --dataset "$DATASET" --seed "$SEED" \
    --batch "$BATCH" --grad-accum "$GA" --seq "$SEQ" --steps "$STEPS" \
    --fp16 --opt muon --sched wsd --lr "$LR" \
    --eval-test \
    --log-every 100 --save-every "$STEPS" \
    --save "$run_dir/model.bin" \
    --samples "$run_dir/samples.txt" \
    --out "$JSONL" \
    "$@" \
    2>&1 | tee "$run_dir/train.log"
  python3 "$MICRO_DIR/v8/audit_spectral_clue3.py" "$arm" "$run_dir/model.bin" | tee "$run_dir/spectral_audit.txt"
}

echo "================================================================"
echo "[SLT PHASE 2.1] P0 Moonlight RMS-Matched Muon & Guardrails Sweep"
echo "================================================================"
run_slt_arm "P0-ctrl" "v8_12l_d256_f896_ng65k" --legacy-muon --muon-lr 3e-2
run_slt_arm "P0-c35"  "v8_12l_d256_f896_ng65k" --muon-c-rms 0.35
run_slt_arm "P0-c45"  "v8_12l_d256_f896_ng65k" --muon-c-rms 0.45
run_slt_arm "P0-c625" "v8_12l_d256_f896_ng65k" --muon-c-rms 0.625

BEST_CRMS="$(python3 - "$OUT_DIR" <<'PY'
import pathlib, re, sys
out = pathlib.Path(sys.argv[1])
cands = [("0.35", "P0-c35"), ("0.45", "P0-c45"), ("0.625", "P0-c625")]
best_c, best_v = "0.45", 1e9
for c, tag in cands:
    log_p = out / tag / "train.log"
    if not log_p.exists():
        continue
    m = re.findall(r"val=([0-9]+\.[0-9]+)", log_p.read_text(errors="replace"))
    if m:
        v = float(m[-1])
        if v < best_v:
            best_v, best_c = v, c
print(best_c)
PY
)"
echo "[P0 WINNER] Selected BEST_CRMS=$BEST_CRMS by validation BPB"

run_slt_arm "P0-full" "v8_12l_d256_f896_ng65k" \
  --muon-c-rms "$BEST_CRMS" --w3-floor 0.05 --wq-stiefel 0.002

echo "================================================================"
echo "[SLT PHASE 2.2] P1-A Chiral vs Naive 2:1 GQA + SU(2) POVM Shootout"
echo "================================================================"
run_slt_arm "P1A-naive"  "v8_12l_naive_gqa" \
  --muon-c-rms "$BEST_CRMS" --w3-floor 0.05 --wq-stiefel 0.002
run_slt_arm "P1A-chiral" "v8_12l_chiral_gqa" \
  --muon-c-rms "$BEST_CRMS" --w3-floor 0.05 --wq-stiefel 0.002

echo "================================================================"
echo "[SLT PHASE 3.1] P1-B Spin+(512,1) Single-Sphere + Pure Bilinear FFN"
echo "================================================================"
run_slt_arm "P1B-spin-bilin" "v8_12l_spin_bilin" \
  --muon-c-rms "$BEST_CRMS" --w3-floor 0.05 --wq-stiefel 0.002
run_slt_arm "P1AB-chiral-spin-bilin" "v8_12l_chiral_spin_bilin" \
  --muon-c-rms "$BEST_CRMS" --w3-floor 0.05 --wq-stiefel 0.002

echo "================================================================"
echo "[SLT PHASE 3.2] P1-C Huginn 1-3xR-1 Looped Trunk (R_eval Sweep 1..8)"
echo "================================================================"
run_slt_arm "P1C-huginn" "v8_huginn_1_3r4_1" \
  --muon-c-rms "$BEST_CRMS" --w3-floor 0.05 --wq-stiefel 0.002

echo "================================================================"
echo "[SLT SHOOTOUT SUMMARY]"
echo "================================================================"
python3 - "$OUT_DIR" <<'PY'
import pathlib, re, sys
out = pathlib.Path(sys.argv[1])
tags = [
    ("P0-ctrl", "v8_12l_d256_f896_ng65k"),
    ("P0-c35", "v8_12l_d256_f896_ng65k"),
    ("P0-c45", "v8_12l_d256_f896_ng65k"),
    ("P0-c625", "v8_12l_d256_f896_ng65k"),
    ("P0-full", "v8_12l_d256_f896_ng65k"),
    ("P1A-naive", "v8_12l_naive_gqa"),
    ("P1A-chiral", "v8_12l_chiral_gqa"),
    ("P1B-spin-bilin", "v8_12l_spin_bilin"),
    ("P1AB-chiral-spin-bilin", "v8_12l_chiral_spin_bilin"),
    ("P1C-huginn", "v8_huginn_1_3r4_1"),
]
print(f"{'Tag':24s} {'Arm':25s} {'val_bpb':>9s} {'test_1K':>9s} {'test_4K':>9s} {'tok/s':>9s}")
print("-" * 92)
for tag, arm in tags:
    lp = out / tag / "train.log"
    if not lp.exists():
        continue
    txt = lp.read_text(errors="replace")
    m_val = re.findall(r"val=([0-9]+\.[0-9]+).*?\(([0-9]+k)/s\)", txt)
    m_te = re.findall(r"\[LOCKED TEST\] T=\d+: ([0-9]+\.[0-9]+) \| 2T\(\d+\)_tail: [0-9]+\.[0-9]+ \| 4T\(\d+\)_tail: ([0-9]+\.[0-9]+)", txt)
    vb = m_val[-1][0] if m_val else "n/a"
    ts = m_val[-1][1] if m_val else "n/a"
    t1 = m_te[-1][0] if m_te else "n/a"
    t4 = m_te[-1][1] if m_te else "n/a"
    print(f"{tag:24s} {arm:25s} {vb:>9s} {t1:>9s} {t4:>9s} {ts:>9s}")
PY

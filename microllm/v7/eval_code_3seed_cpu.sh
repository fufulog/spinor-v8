#!/usr/bin/env bash
# Locked 3-seed (42, 43, 44 = 432 draws/arm) 18-task Blood spec-to-code benchmark on pure CPU!
# Uses `code_v6_cpu` (exact parity with `code_v6`) + official `runs/daughter/build/spinor_train daughter-grade`.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

CKPT=${1:?Usage: eval_code_3seed_cpu.sh CKPT OUT_DIR}
OUT=${2:?Usage: eval_code_3seed_cpu.sh CKPT OUT_DIR}
PROMPTS=runs/daughter/test/prompts.bin
GRADER=runs/daughter/build/spinor_train
CODE_BIN=runs/v6/build/code_v6_cpu
DRAWS=8

mkdir -p "$OUT"
for SEED in 42 43 44; do
  SD="$OUT/s$SEED"
  mkdir -p "$SD"
  "$CODE_BIN" "$CKPT" "$PROMPTS" "$SD/mute.bin" --policy 0 --draws "$DRAWS" --seed "$SEED" 2>&1 | tee "$SD/mute.log"
  "$CODE_BIN" "$CKPT" "$PROMPTS" "$SD/live.bin" --policy 1 --draws "$DRAWS" --seed "$SEED" 2>&1 | tee "$SD/live.log"
  python3 - "$SD/mute.bin" "$SD/live.bin" "$SD/triad.bin" "$DRAWS" <<'PY'
import sys
def frames(p):
    d = open(p, "rb").read().split(b"\0")
    assert d[-1] == b""
    return d[:-1]
m, l, out_p, draws = frames(sys.argv[1]), frames(sys.argv[2]), sys.argv[3], int(sys.argv[4])
assert len(m) == len(l) == 18 * draws
with open(out_p, "wb") as f:
    for t in range(18):
        for arm in (m, l, l):
            for body in arm[t*draws:(t+1)*draws]:
                f.write(body + b"\0")
PY
  rm -rf "$SD/sandbox" && mkdir -p "$SD/sandbox"
  cp blood_eval/sandbox/package.blood "$SD/sandbox/"
  # Run official grader inside isolated cgroup just in case a buggy candidate loops/allocates!
  systemd-run --user --scope --collect --quiet -p MemoryMax=4G -p MemorySwapMax=0 \
    "$GRADER" daughter-grade "$SD/sandbox" "$SD/triad.bin" "$DRAWS" > "$SD/graded.csv" 2> "$SD/grade.log"
  rm -rf "$SD/sandbox"
done

python3 - "$OUT" <<'PY'
import csv, os, sys
out = sys.argv[1]
print(f"=== LOCKED 3-SEED (42,43,44 = 432 draws/arm) BLOOD COMPILER BENCHMARK: {out} ===")
print(f"{'arm':<16s} {'checked':>9s} {'passed':>8s} {'chk_d0':>8s} {'pass_d0':>8s} {'any_chk':>8s} {'any_pass':>9s}  solved_tasks")
for col, name in [("base", "v6_muted"), ("copy", "v6_live_ridge")]:
    rows = []
    for s in (42, 43, 44):
        rows.extend(r for r in csv.DictReader(open(os.path.join(out, f"s{s}", "graded.csv"))) if r["arm"] == col)
    chk = sum(int(r["checked"]) for r in rows)
    pas = sum(int(r["passed"]) for r in rows)
    chk0 = sum(int(r["checked"]) for r in rows if int(r["draw"]) == 0)
    pas0 = sum(int(r["passed"]) for r in rows if int(r["draw"]) == 0)
    tasks = sorted(set(r["task"] for r in rows))
    any_chk = sum(1 for t in tasks if any(int(r["checked"]) for r in rows if r["task"] == t))
    solved = sorted(set(r["task"] for r in rows if int(r["passed"])))
    by_t = {t: sum(int(r["passed"]) for r in rows if r["task"] == t) for t in solved}
    print(f"{name:<16s} {chk:4d}/{len(rows):<4d} {pas:3d}/{len(rows):<4d} {chk0:3d}/54   {pas0:3d}/54   {any_chk:3d}/18    {len(solved):3d}/18    {by_t}")
PY

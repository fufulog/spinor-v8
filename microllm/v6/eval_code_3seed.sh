#!/usr/bin/env bash
# Locked 3-seed (42, 43, 44 = 432 draws/arm) 18-task Blood spec-to-code benchmark.
# Strictly separate from next-byte BPB.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

CKPT=${1:?Usage: eval_code_3seed.sh CKPT OUT_DIR [draws=8]}
DIR=${2:?Usage: eval_code_3seed.sh CKPT OUT_DIR [draws=8]}
DRAWS=${3:-8}

for s in 42 43 44; do
    test -s "$DIR/code_seed$s/graded.csv" || bash v6/eval_code.sh "$CKPT" "$DIR/code_seed$s" "$s" "$DRAWS" | tee "$DIR/code_seed$s.log"
done

python3 - "$DIR" "$DRAWS" <<'PY'
import csv, sys
d, draws = sys.argv[1], int(sys.argv[2])
rows = []
for s in (42, 43, 44):
    for r in csv.DictReader(open(f"{d}/code_seed{s}/graded.csv")):
        r["seed"] = str(s)
        rows.append(r)
names = {"base": "v6_muted", "copy": "v6_live_ridge", "daughter": "v6_live_z4guard"}
print(f"\n=== 3-SEED AGGREGATE ({d}, seeds 42/43/44, {draws} draws/task = {18*3*draws} draws/arm) ===")
print(f"{'arm':<18s} {'checked':>9s} {'passed':>8s} {'chk_d0':>8s} {'pass_d0':>8s} {'tasks_chk':>10s} {'tasks_pass':>11s}  solved_tasks (passes)")
for col in ("base", "copy", "daughter"):
    ar = [r for r in rows if r["arm"] == col]
    chk = sum(int(r["checked"]) for r in ar)
    pas = sum(int(r["passed"]) for r in ar)
    chk0 = sum(int(r["checked"]) for r in ar if int(r["draw"]) == 0)
    pas0 = sum(int(r["passed"]) for r in ar if int(r["draw"]) == 0)
    tasks = sorted(set(r["task"] for r in ar))
    t_chk = sum(1 for t in tasks if any(int(r["checked"]) for r in ar if r["task"] == t))
    solved = [(t, sum(int(r["passed"]) for r in ar if r["task"] == t)) for t in tasks]
    solved = [(t, c) for t, c in solved if c > 0]
    print(f"{names[col]:<18s} {chk:4d}/{len(ar):<4d} {pas:3d}/{len(ar):<4d} {chk0:3d}/54   {pas0:3d}/54    {t_chk:3d}/18      {len(solved):3d}/18      {solved}")
PY

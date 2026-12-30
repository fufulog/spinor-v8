#!/usr/bin/env bash
# Evaluate a Spinor V6 checkpoint on the locked 18-task Blood spec-to-code
# compiler benchmark (evidence/written/code_benchmark_protocol.md).
# Completely separate from next-byte BPB! Grades 3 V6 arms as a triad:
#   arm 0 ("base")     = V6 muted Ridge (--policy 0)
#   arm 1 ("copy")     = V6 live Ridge  (--policy 1)
#   arm 2 ("daughter") = V6 live Ridge + Z4 Spinor-Stack closer guard (--policy 1 --z4-guard)
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

CKPT=${1:-ckpts/blood_v6_ridge_6k.bin}
OUT=${2:-runs/v6/code_6k}
SEED=${3:-42}
DRAWS=${4:-8}
PROMPTS=runs/daughter/test/prompts.bin
GRADER=runs/daughter/build/spinor_train

mkdir -p "$OUT"
make -s -f v6/Makefile runs/v6/build/code_v6

./runs/v6/build/code_v6 "$CKPT" "$PROMPTS" "$OUT/mute.bin"     --policy 0 --draws "$DRAWS" --seed "$SEED" 2>&1 | tee "$OUT/mute.log"
./runs/v6/build/code_v6 "$CKPT" "$PROMPTS" "$OUT/live.bin"     --policy 1 --draws "$DRAWS" --seed "$SEED" 2>&1 | tee "$OUT/live.log"
./runs/v6/build/code_v6 "$CKPT" "$PROMPTS" "$OUT/z4_guard.bin" --policy 1 --draws "$DRAWS" --seed "$SEED" --z4-guard 2>&1 | tee "$OUT/z4_guard.log"

python3 - "$OUT/mute.bin" "$OUT/live.bin" "$OUT/z4_guard.bin" "$OUT/triad.bin" "$DRAWS" <<'PY'
import sys
def frames(p):
    d = open(p, "rb").read().split(b"\0")
    assert d[-1] == b""
    return d[:-1]
m, l, z, out_p, draws = frames(sys.argv[1]), frames(sys.argv[2]), frames(sys.argv[3]), sys.argv[4], int(sys.argv[5])
assert len(m) == len(l) == len(z) == 18 * draws
with open(out_p, "wb") as f:
    for t in range(18):
        for arm in (m, l, z):
            for body in arm[t*draws:(t+1)*draws]:
                f.write(body + b"\0")
PY

rm -rf "$OUT/sandbox"
mkdir -p "$OUT/sandbox"
cp blood_eval/sandbox/package.blood "$OUT/sandbox/"
"$GRADER" daughter-grade "$OUT/sandbox" "$OUT/triad.bin" "$DRAWS" > "$OUT/graded.csv" 2> "$OUT/grade.log"
rm -rf "$OUT/sandbox"

python3 - "$OUT/graded.csv" "$DRAWS" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
draws = int(sys.argv[2])
names = {"base": "v6_muted", "copy": "v6_live_ridge", "daughter": "v6_live_z4guard"}
print(f"{'arm':<18s} {'checked':>9s} {'passed':>8s} {'chk_d0':>8s} {'any_chk':>9s} {'any_pass':>9s}  solved_tasks")
for col in ("base", "copy", "daughter"):
    ar = [r for r in rows if r["arm"] == col]
    chk = sum(int(r["checked"]) for r in ar)
    pas = sum(int(r["passed"]) for r in ar)
    chk0 = sum(int(r["checked"]) for r in ar if int(r["draw"]) == 0)
    tasks = sorted(set(r["task"] for r in ar))
    any_chk = sum(1 for t in tasks if any(int(r["checked"]) for r in ar if r["task"] == t))
    solved = [t for t in tasks if any(int(r["passed"]) for r in ar if r["task"] == t)]
    print(f"{names[col]:<18s} {chk:4d}/{len(ar):<4d} {pas:3d}/{len(ar):<4d} {chk0:3d}/18   {any_chk:3d}/18    {len(solved):3d}/18    {solved}")
PY

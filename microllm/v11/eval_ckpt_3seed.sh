#!/usr/bin/env bash
# Locked 3-seed (42, 43, 44 = 432 draws) real Blood compiler (`blood check` + `blood test`)
# benchmark for any 41.2M Spinor-V7-6L checkpoint (identical harness to v8/eval_coder_mem.sh).
# Usage: bash v11/eval_ckpt_3seed.sh <ckpt_path> <out_tag>
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

CKPT="$1"
TAG="$2"
PROMPTS=runs/daughter/test/prompts.bin
GRADER=runs/daughter/build/spinor_train
BIN=runs/v8/build/code_v8_mem
OUT="runs/v11/coder_eval/$TAG"
DRAWS=8
THREADS=12

mkdir -p "$OUT"
for SEED in 42 43 44; do
  if [ ! -f "$OUT/s${SEED}.bin" ]; then
    nice -n 5 "$BIN" "$CKPT" "$PROMPTS" "$OUT/s${SEED}.bin" \
      --mem-mode 0 --penalty 1.18 --policy 1 --draws "$DRAWS" --seed "$SEED" --threads "$THREADS" \
      2>&1 | tee "$OUT/s${SEED}.log"
  fi
done

python3 - "$OUT" "$GRADER" "$DRAWS" "$TAG" <<'PY'
import csv, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

out_dir, grader, draws, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
base42 = [r for r in csv.DictReader(open("runs/v7/coder_v2_cpu_3seed/s42/live_graded.csv"))
          if r["arm"] == "base" and r["draw"] == "0"]
TASKS = [r["task"] for r in base42]
assert len(TASKS) == 18

def frames(p):
    d = open(p, "rb").read().split(b"\0")
    assert d[-1] == b""
    return d[:-1]

def run_grade(triad_bytes, n_draws, timeout_s=35):
    sb = tempfile.mkdtemp(prefix="bld_v11_", dir="/tmp")
    tb = os.path.join(sb, "t.bin")
    try:
        shutil.copy("blood_eval/sandbox/package.blood", sb)
        open(tb, "wb").write(triad_bytes)
        res = subprocess.run(
            ["systemd-run", "--user", "--scope", "--collect", "--quiet",
             "-p", "MemoryMax=2G", "-p", "MemorySwapMax=0",
             "-p", f"RuntimeMaxSec={timeout_s}s",
             grader, "daughter-grade", sb, tb, str(n_draws)],
            capture_output=True, text=True
        )
        if res.returncode == 0 and res.stdout.startswith("task,arm,draw"):
            return list(csv.DictReader(res.stdout.splitlines()))
        return None
    finally:
        shutil.rmtree(sb, ignore_errors=True)

def pack_subset(arr, active_pairs, draw_list):
    buf = bytearray()
    for t in range(18):
        for a in range(3):
            for d in draw_list:
                if a == 0 and (t, d) in active_pairs:
                    buf += arr[t * draws + d]
                buf.append(0)
    return bytes(buf)

def grade_seed(seed):
    csv_path = os.path.join(out_dir, f"s{seed}.csv")
    if os.path.exists(csv_path):
        return list(csv.DictReader(open(csv_path)))
    arr = frames(os.path.join(out_dir, f"s{seed}.bin"))
    assert len(arr) == 18 * draws
    rows_by_key = {}
    def solve(pairs):
        if not pairs:
            return
        d_list = sorted(set(d for _, d in pairs))
        tb = pack_subset(arr, set(pairs), d_list)
        res = run_grade(tb, len(d_list), timeout_s=(45 if len(pairs) > 36 else 25))
        if res is not None:
            d_map = {i: d for i, d in enumerate(d_list)}
            p_set = set(pairs)
            for r in res:
                if r["arm"] != "base":
                    continue
                ti = TASKS.index(r["task"])
                di = d_map[int(r["draw"])]
                if (ti, di) in p_set:
                    rows_by_key[(ti, di)] = dict(
                        task=r["task"], arm=tag, draw=str(di),
                        checked=r["checked"], passed=r["passed"], oom="0"
                    )
            return
        if len(pairs) == 1:
            ti, di = pairs[0]
            rows_by_key[(ti, di)] = dict(
                task=TASKS[ti], arm=tag, draw=str(di),
                checked="1", passed="0", oom="1"
            )
            return
        mid = len(pairs) // 2
        solve(pairs[:mid])
        solve(pairs[mid:])
    solve([(t, d) for d in range(draws) for t in range(18)])
    ordered = [rows_by_key[(t, d)] for t in range(18) for d in range(draws)]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "arm", "draw", "checked", "passed", "oom"])
        w.writeheader()
        w.writerows(ordered)
    return ordered

with ThreadPoolExecutor(max_workers=3) as ex:
    all_rows = []
    for rows in ex.map(grade_seed, (42, 43, 44)):
        all_rows.extend(rows)

def show(name, rows):
    chk = sum(int(r["checked"]) for r in rows)
    pas = sum(int(r["passed"]) for r in rows)
    chk0 = sum(int(r["checked"]) for r in rows if int(r["draw"]) == 0)
    pas0 = sum(int(r["passed"]) for r in rows if int(r["draw"]) == 0)
    oom = sum(int(r.get("oom", "0")) for r in rows)
    any_chk = sum(1 for t in TASKS if any(int(r["checked"]) for r in rows if r["task"] == t))
    solved = sorted(set(r["task"] for r in rows if int(r["passed"])))
    by_t = {t: sum(int(r["passed"]) for r in rows if r["task"] == t) for t in solved}
    print(f"{name:<24s} {chk:4d}/{len(rows):<4d} {pas:3d}/{len(rows):<4d} chk_d0={chk0:2d}/54 pass_d0={pas0:2d}/54 any_chk={any_chk:2d}/18 any_pass={len(solved):2d}/18 oom={oom} {by_t}")

base_rows = []
for s in (42, 43, 44):
    base_rows.extend(r for r in csv.DictReader(open(f"runs/v7/coder_v2_cpu_3seed/s{s}/live_graded.csv")) if r["arm"] == "base")
show("Coder-v2 (locked ref)", base_rows)
show(tag, all_rows)
PY

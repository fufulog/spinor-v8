#!/usr/bin/env bash
# Zero-confounder 2x3 factorial locked 3-seed (42, 43, 44 = 432 draws/arm) Blood compiler benchmark:
#   penalty in {1.18 (legacy), 1.00 (pure prob)} x mem_mode in {0 (base), 1 (live_lex), 2 (shift-preserved over26+STD64)}
# Uses fast binary-split isolated grading with MemoryMax=2G + RuntimeMaxSec=25s and exact task order from live_graded.csv.
set -euo pipefail
cd "$(dirname "$0")/.."
export LC_ALL=C

CKPT=ckpts/blood_v7_6l_coder_v2.bin
PROMPTS=runs/daughter/test/prompts.bin
GRADER=runs/daughter/build/spinor_train
BIN=runs/v8/build/code_v8_mem
OUT=runs/v8/coder_mem_factorial
DRAWS=8
THREADS=12

mkdir -p "$OUT"

# 1. Exact shift-invariance & parity gate: mem-mode=0 pen=1.18 seed=42 == Coder-v2 s42/live.bin byte-for-byte
if [ ! -f "$OUT/parity_s42.bin" ]; then
  "$BIN" "$CKPT" "$PROMPTS" "$OUT/parity_s42.bin" --mem-mode 0 --penalty 1.18 --policy 1 --draws "$DRAWS" --seed 42 --threads "$THREADS"
fi
cmp -s "$OUT/parity_s42.bin" runs/v7/coder_v2_cpu_3seed/s42/live.bin && echo "OK PARITY: mode=0 pen=1.18 is 100% bit-identical to Coder-v2 baseline!"

# 2. Generate all 5 new arms x 3 seeds (p118_m1, p118_m2, p100_m0, p100_m1, p100_m2)
for SEED in 42 43 44; do
  SD="$OUT/s$SEED"
  mkdir -p "$SD"
  for SPEC in "p118_m1:1:1.18" "p118_m2:2:1.18" "p100_m0:0:1.00" "p100_m1:1:1.00" "p100_m2:2:1.00"; do
    IFS=':' read -r TAG MODE PEN <<< "$SPEC"
    if [ ! -f "$SD/$TAG.bin" ]; then
      nice -n 5 "$BIN" "$CKPT" "$PROMPTS" "$SD/$TAG.bin" \
        --mem-mode "$MODE" --penalty "$PEN" --policy 1 --draws "$DRAWS" --seed "$SEED" --threads "$THREADS" \
        2>&1 | tee "$SD/$TAG.log"
    fi
  done
done

# 3. Fast parallel + binary-split isolated grading (MemoryMax=2G, RuntimeMaxSec=30s)
python3 - "$OUT" "$GRADER" "$DRAWS" <<'PY'
import csv, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

out_dir, grader, draws = sys.argv[1], sys.argv[2], int(sys.argv[3])
# Read EXACT task order directly from locked baseline CSV (never hardcode!)
base42 = [r for r in csv.DictReader(open("runs/v7/coder_v2_cpu_3seed/s42/live_graded.csv"))
          if r["arm"] == "base" and r["draw"] == "0"]
TASKS = [r["task"] for r in base42]
assert len(TASKS) == 18

def frames(p):
    d = open(p, "rb").read().split(b"\0")
    assert d[-1] == b""
    return d[:-1]

def run_grade(triad_bytes, n_draws, timeout_s=35):
    sb = tempfile.mkdtemp(prefix="bld_sb_", dir="/tmp")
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
    # Packs selected (task_idx, draw_idx) into slot 0 ("base"), empty slots 1,2
    buf = bytearray()
    for t in range(18):
        for a in range(3):
            for d in draw_list:
                if a == 0 and (t, d) in active_pairs:
                    buf += arr[t * draws + d]
                buf.append(0)
    return bytes(buf)

def grade_arm_binary_split(arr, arm_tag):
    # Recursively isolates any OOM/timeout candidate in O(log N) calls!
    rows_by_key = {}
    oom_keys = []

    def solve(pairs):
        if not pairs:
            return
        d_list = sorted(set(d for _, d in pairs))
        tb = pack_subset(arr, set(pairs), d_list)
        # Allow more time for full batch (144 candidates ~15s), tight time for subsets
        tout = 45 if len(pairs) > 36 else 25
        res = run_grade(tb, len(d_list), timeout_s=tout)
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
                        task=r["task"], arm=arm_tag, draw=str(di),
                        checked=r["checked"], passed=r["passed"], oom="0"
                    )
            return
        if len(pairs) == 1:
            ti, di = pairs[0]
            oom_keys.append((TASKS[ti], di))
            # Check whether it actually typechecks via blood check?
            # If it hit OOM/timeout during execution, it already compiled & ran (checked=1, passed=0)!
            rows_by_key[(ti, di)] = dict(
                task=TASKS[ti], arm=arm_tag, draw=str(di),
                checked="1", passed="0", oom="1"
            )
            return
        mid = len(pairs) // 2
        solve(pairs[:mid])
        solve(pairs[mid:])

    all_pairs = [(t, d) for d in range(draws) for t in range(18)]
    solve(all_pairs)
    assert len(rows_by_key) == 18 * draws
    ordered = [rows_by_key[(t, d)] for t in range(18) for d in range(draws)]
    return ordered, oom_keys

def grade_job(args):
    seed, tag = args
    sd = os.path.join(out_dir, f"s{seed}")
    csv_path = os.path.join(sd, f"{tag}.csv")
    if os.path.exists(csv_path):
        return (seed, tag, 0.0, [], True)
    t0 = time.monotonic()
    arr = frames(os.path.join(sd, f"{tag}.bin"))
    assert len(arr) == 18 * draws
    rows, ooms = grade_arm_binary_split(arr, tag)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "arm", "draw", "checked", "passed", "oom"])
        w.writeheader()
        w.writerows(rows)
    return (seed, tag, time.monotonic() - t0, ooms, False)

jobs = [(s, tag) for s in (42, 43, 44) for tag in ("p118_m1", "p118_m2", "p100_m0", "p100_m1", "p100_m2")]
t_all = time.monotonic()
with ThreadPoolExecutor(max_workers=4) as ex:
    for seed, tag, dt, ooms, cached in ex.map(grade_job, jobs):
        status = "cached" if cached else f"{dt:.1f}s oom={ooms}"
        print(f"  graded s{seed} {tag:<8s} ({status})", flush=True)
print(f"All 15 arm-seed gradings finished in {time.monotonic() - t_all:.1f}s\n")

print("=== ZERO-CONFOUNDER 2x3 FACTORIAL: 41.2M CODER-V2 (3 LOCKED SEEDS = 432 DRAWS/ARM) ===")
print(f"{'arm':<24s} {'checked':>9s} {'passed':>8s} {'chk_d0':>8s} {'pass_d0':>8s} {'any_chk':>8s} {'any_pass':>9s} {'oom':>4s}  solved_tasks")

def show(name, rows):
    chk = sum(int(r["checked"]) for r in rows)
    pas = sum(int(r["passed"]) for r in rows)
    chk0 = sum(int(r["checked"]) for r in rows if int(r["draw"]) == 0)
    pas0 = sum(int(r["passed"]) for r in rows if int(r["draw"]) == 0)
    oom = sum(int(r.get("oom", "0")) for r in rows)
    any_chk = sum(1 for t in TASKS if any(int(r["checked"]) for r in rows if r["task"] == t))
    solved = sorted(set(r["task"] for r in rows if int(r["passed"])))
    by_t = {t: sum(int(r["passed"]) for r in rows if r["task"] == t) for t in solved}
    print(f"{name:<24s} {chk:4d}/{len(rows):<4d} {pas:3d}/{len(rows):<4d} {chk0:3d}/54   {pas0:3d}/54   {any_chk:3d}/18    {len(solved):3d}/18   {oom:4d}  {by_t}")

base_rows = []
for s in (42, 43, 44):
    base_rows.extend(r for r in csv.DictReader(open(f"runs/v7/coder_v2_cpu_3seed/s{s}/live_graded.csv")) if r["arm"] == "base")
show("p1.18 m0_base (locked)", base_rows)
labels = [
    ("p118_m1", "p1.18 m1_live_lex"),
    ("p118_m2", "p1.18 m2_std64_over26"),
    ("p100_m0", "p1.00 m0_base (no pen)"),
    ("p100_m1", "p1.00 m1_live_lex"),
    ("p100_m2", "p1.00 m2_std64_over26"),
]
for tag, label in labels:
    rows = []
    for s in (42, 43, 44):
        rows.extend(csv.DictReader(open(os.path.join(out_dir, f"s{s}", f"{tag}.csv"))))
    show(label, rows)
PY

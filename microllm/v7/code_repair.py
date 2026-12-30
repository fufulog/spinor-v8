#!/usr/bin/env python3
"""
Equal-budget Test-Time Compute comparison on the 18-task Blood compiler benchmark:
  - Control:   N = 32 unguided draws/task (v6_live_ridge)
  - Treatment: 16 Round-0 draws + 16 Round-1 compiler-error repair draws (total 32 draws/task)
Both graded via the official `runs/daughter/build/spinor_train daughter-grade` binary.
Strictly separated from BPB and locked 8-draw benchmarks.
"""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

PROMPTS = "runs/daughter/test/prompts.bin"
GRADER = "runs/daughter/build/spinor_train"
CODE_BIN = os.environ.get("CODE_V6_BIN", "runs/v6/build/code_v6")
PKG_FILE = "blood_eval/sandbox/package.blood"

def read_frames(path):
    parts = open(path, "rb").read().split(b"\0")
    assert parts[-1] == b""
    return parts[:-1]

def write_triad(arm0, arm1, arm2, out_path, draws):
    assert len(arm0) == len(arm1) == len(arm2) == 18 * draws
    with open(out_path, "wb") as f:
        for t in range(18):
            for arm in (arm0, arm1, arm2):
                for body in arm[t * draws : (t + 1) * draws]:
                    f.write(body + b"\0")

def run_official_grade(triad_path, draws, workdir):
    sb = os.path.join(workdir, "sandbox")
    shutil.rmtree(sb, ignore_errors=True)
    os.makedirs(sb, exist_ok=True)
    shutil.copy(PKG_FILE, os.path.join(sb, "package.blood"))
    csv_out = os.path.join(workdir, "graded.csv")
    with open(csv_out, "w") as fout, open(os.path.join(workdir, "grade.log"), "w") as ferr:
        subprocess.run([GRADER, "daughter-grade", sb, triad_path, str(draws)],
                       stdout=fout, stderr=ferr, check=True)
    shutil.rmtree(sb, ignore_errors=True)
    return list(csv.DictReader(open(csv_out)))

def get_blood_diag(prompt_bytes, body_bytes, sb_dir):
    with open(os.path.join(sb_dir, "main.blood"), "wb") as f:
        f.write(prompt_bytes + body_bytes + b"\n")
    r = subprocess.run(["blood", "check"], cwd=sb_dir, capture_output=True, text=True)
    if r.returncode == 0:
        return "type-checked cleanly, but returned wrong value on unit tests"
    lines = [ln.strip() for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip()]
    diag = lines[0] if lines else "compile error"
    return diag[:140]

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 v7/code_repair.py CKPT OUT_DIR [seed=42]", file=sys.stderr)
        sys.exit(1)
    ckpt = sys.argv[1]
    out_dir = sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    os.makedirs(out_dir, exist_ok=True)
    prompts = read_frames(PROMPTS)
    assert len(prompts) == 18

    # 1. Generate 32 unguided draws (first 16 also serve as Round 0!)
    ung_bin = os.path.join(out_dir, "unguided_32.bin")
    subprocess.run([CODE_BIN, ckpt, PROMPTS, ung_bin, "--policy", "1", "--draws", "32", "--seed", str(seed)], check=True)
    ung_frames = read_frames(ung_bin)
    r0_frames = []
    for t in range(18):
        r0_frames.extend(ung_frames[t * 32 : t * 32 + 16])

    # 2. Grade Round 0 (16 draws) via official grader (replicated across triad slots)
    r0_triad = os.path.join(out_dir, "r0_triad.bin")
    write_triad(r0_frames, r0_frames, r0_frames, r0_triad, 16)
    r0_rows = [r for r in run_official_grade(r0_triad, 16, out_dir) if r["arm"] == "base"]

    # Map task index -> Round 0 results (preserve prompt order!)
    # Group r0_rows in order of appearance (18 tasks x 16 draws)
    task_names = []
    by_task = {}
    for r in r0_rows:
        if r["task"] not in by_task:
            task_names.append(r["task"])
            by_task[r["task"]] = []
        by_task[r["task"]].append(r)
    assert len(task_names) == 18

    # 3. Build Round-1 repair prompts using exact compiler diagnostics on Round-0 best draft
    sb = tempfile.mkdtemp(prefix="rep_diag_")
    try:
        shutil.copy(PKG_FILE, os.path.join(sb, "package.blood"))
        rep_prompts = []
        for t in range(18):
            tname = task_names[t]
            rows_t = by_task[tname]
            # Pick best FAILING Round-0 draw (prefer checked=1 & passed=0, else shortest non-empty failing draw)
            best_d = 0
            fail_checked = [int(r["draw"]) for r in rows_t if int(r["checked"]) == 1 and int(r["passed"]) == 0]
            if fail_checked:
                best_d = fail_checked[0]
            else:
                fail_any = [int(r["draw"]) for r in rows_t if int(r["passed"]) == 0]
                if fail_any:
                    best_d = min(fail_any, key=lambda d: max(1, len(r0_frames[t * 16 + d])))
            draft = r0_frames[t * 16 + best_d]
            diag = get_blood_diag(prompts[t], draft, sb)
            # Place repair comment right before the target function's doc-comment block
            # (preserving any helper functions above it cleanly for multi-function prompts)
            ptxt = prompts[t].decode("utf-8", "replace")
            pub_pos = ptxt.rfind("\npub fn ")
            if pub_pos >= 0:
                ins = pub_pos + 1
                while ins > 0:
                    prev_nl = ptxt.rfind("\n", 0, ins - 1)
                    line = ptxt[prev_nl + 1 : ins]
                    if line.lstrip().startswith("///"):
                        ins = prev_nl + 1 if prev_nl >= 0 else 0
                    else:
                        break
                prefix, target_part = ptxt[:ins], ptxt[ins:]
            else:
                prefix, target_part = "namespace sandbox\n\n", ptxt[len("namespace sandbox"):].lstrip("\n")
            draft_lines = "\n".join("// " + ln for ln in draft.decode("utf-8", "replace").splitlines()[:8])
            rp = (
                f"{prefix}"
                f"// Previous attempt failed: {diag}\n"
                f"{draft_lines}\n"
                "// Fix the bug and write a clean, correct implementation:\n"
                f"{target_part}"
            ).encode("utf-8")
            rep_prompts.append(rp)
    finally:
        shutil.rmtree(sb, ignore_errors=True)

    rep_p_path = os.path.join(out_dir, "repair_prompts.bin")
    with open(rep_p_path, "wb") as f:
        for rp in rep_prompts:
            f.write(rp + b"\0")

    # 4. Generate 16 Round-1 repair draws with shifted seed
    r1_bin = os.path.join(out_dir, "repair_r1_16.bin")
    subprocess.run([CODE_BIN, ckpt, rep_p_path, r1_bin, "--policy", "1", "--draws", "16", "--seed", str(seed + 100)], check=True)
    r1_frames = read_frames(r1_bin)

    # 5. Combine Round 0 (16) + Round 1 (16) = 32 draws/task and grade side-by-side vs Unguided 32!
    comb_frames = []
    for t in range(18):
        comb_frames.extend(r0_frames[t * 16 : (t + 1) * 16])
        comb_frames.extend(r1_frames[t * 16 : (t + 1) * 16])

    cmp_triad = os.path.join(out_dir, "cmp_32_triad.bin")
    # base = unguided_32, copy = repair_16_16, daughter = repair_r1_only (padded with r0)
    write_triad(ung_frames, comb_frames, comb_frames, cmp_triad, 32)
    rows = run_official_grade(cmp_triad, 32, out_dir)

    print(f"\n=== EQUAL-BUDGET TEST-TIME COMPUTE (N=32 draws/task, ckpt={ckpt}, seed={seed}) ===")
    print(f"{'arm':<18s} {'checked':>9s} {'passed':>8s} {'tasks_chk':>10s} {'tasks_pass':>11s}  solved_tasks")
    summary_rows = []
    copy_all = [r for r in rows if r["arm"] == "copy"]
    views = [
        ("round0_16",    [r for r in copy_all if int(r["draw"]) < 16]),
        ("round1_16",    [r for r in copy_all if int(r["draw"]) >= 16]),
        ("unguided_32",  [r for r in rows if r["arm"] == "base"]),
        ("repair_16+16", copy_all),
    ]
    for label, ar in views:
        chk = sum(int(r["checked"]) for r in ar)
        pas = sum(int(r["passed"]) for r in ar)
        t_chk = sum(1 for t in task_names if any(int(r["checked"]) for r in ar if r["task"] == t))
        solved = [(t, sum(int(r["passed"]) for r in ar if r["task"] == t)) for t in task_names]
        solved = [(t, c) for t, c in solved if c > 0]
        print(f"{label:<18s} {chk:4d}/{len(ar):<4d} {pas:3d}/{len(ar):<4d} {t_chk:3d}/18      {len(solved):3d}/18      {solved}")
        summary_rows.append({
            "arm": label, "checked": chk, "total": len(ar), "passed": pas,
            "tasks_chk": t_chk, "tasks_pass": len(solved),
            "solved_tasks": ";".join(f"{t}:{c}" for t, c in solved),
        })
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as sf:
        w = csv.DictWriter(sf, fieldnames=["arm", "checked", "total", "passed", "tasks_chk", "tasks_pass", "solved_tasks"])
        w.writeheader()
        w.writerows(summary_rows)

if __name__ == "__main__":
    main()

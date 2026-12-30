#!/usr/bin/env python3
"""Assemble and summarise the written-components spec-to-code benchmark."""
import csv
import sys


def frames(path):
    data = open(path, "rb").read()
    parts = data.split(b"\0")
    if parts[-1] != b"":
        raise SystemExit(f"{path}: missing final NUL")
    return parts[:-1]


def assemble(prompts_path, responses_path, local_path, full_path, outdir, daughter_path=None):
    prompts = frames(prompts_path)
    old = frames(responses_path)
    local = frames(local_path)
    full = frames(full_path)
    ntask, draws = 18, 8
    if len(prompts) != ntask or len(old) != ntask * 3 * draws:
        raise SystemExit("unexpected prompt or base response count")
    if len(local) != ntask * draws or len(full) != ntask * draws:
        raise SystemExit("unexpected written response count")
    own_daughter = frames(daughter_path) if daughter_path else None
    if own_daughter is not None and len(own_daughter) != ntask * draws:
        raise SystemExit("unexpected daughter response count")
    for name, table in (("local", local), ("full", full)):
        with open(f"{outdir}/{name}.triad.bin", "wb") as out:
            for t in range(ntask):
                parent = old[t * 3 * draws : t * 3 * draws + draws]
                if own_daughter is None:
                    daughter = old[t * 3 * draws + 2 * draws : t * 3 * draws + 3 * draws]
                else:
                    daughter = own_daughter[t * draws : (t + 1) * draws]
                written = table[t * draws : (t + 1) * draws]
                for arm in (parent, daughter, written):
                    for body in arm:
                        out.write(body + b"\0")


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def summarize(old_csv, local_csv, full_csv, local_struct, full_struct, outdir):
    old = None if old_csv == "-" else read_rows(old_csv)
    local_rows = read_rows(local_csv)
    full_rows = read_rows(full_csv)
    if len(local_rows) != 432 or len(full_rows) != 432:
        raise SystemExit("expected 432 verdict rows per file")
    if old is not None and len(old) != 432:
        raise SystemExit("expected 432 old verdict rows")
    tasks = []
    for row in local_rows:
        if row["task"] not in tasks:
            tasks.append(row["task"])
    if len(tasks) != 18:
        raise SystemExit("expected 18 tasks")
    if old is not None:
        old_tasks = []
        for row in old:
            if row["task"] not in old_tasks:
                old_tasks.append(row["task"])
        if old_tasks != tasks:
            raise SystemExit("old task order mismatch")
    tidx = {t: i for i, t in enumerate(tasks)}

    def lookup(rows, task, col, draw):
        for r in rows:
            if r["task"] == task and r["arm"] == col and int(r["draw"]) == draw:
                return (int(r["checked"]), int(r["passed"]))
        raise SystemExit(f"missing verdict {task} {col} {draw}")

    verdicts = {}
    for t in tasks:
        for d in range(8):
            p_loc = lookup(local_rows, t, "base", d)
            d_loc = lookup(local_rows, t, "copy", d)
            if lookup(full_rows, t, "base", d) != p_loc:
                raise SystemExit(f"parent mismatch {t} {d}")
            if lookup(full_rows, t, "copy", d) != d_loc:
                raise SystemExit(f"daughter mismatch {t} {d}")
            if old is not None:
                if lookup(old, t, "base", d) != p_loc:
                    raise SystemExit(f"parent differs from old compiled.csv {t} {d}")
                if lookup(old, t, "daughter", d) != d_loc:
                    raise SystemExit(f"daughter differs from old compiled.csv {t} {d}")
            verdicts[(t, "parent", d)] = p_loc
            verdicts[(t, "daughter", d)] = d_loc
            verdicts[(t, "written-local", d)] = lookup(local_rows, t, "daughter", d)
            verdicts[(t, "written-full", d)] = lookup(full_rows, t, "daughter", d)

    # Structure rows from probes/written/cases.
    def struct_load(path, arm_map):
        result = {}
        rows = read_rows(path)
        if len(rows) != 432:
            raise SystemExit(f"{path}: expected 432 rows")
        for r in rows:
            t = int(r["task_index"])
            d = int(r["draw"])
            arm = arm_map[r["arm"]]
            result[(tasks[t], arm, d)] = {
                "tokens": int(r["tokens"]),
                "ends_brace": int(r["ends_brace"]),
                "balanced": int(r["balanced"]),
                "rounds": int(r["rounds"]),
            }
        return result

    local_map = {"base": "parent", "copy": "daughter", "daughter": "written-local"}
    full_map = {"base": "parent", "copy": "daughter", "daughter": "written-full"}
    sl = struct_load(local_struct, local_map)
    sf = struct_load(full_struct, full_map)
    for key, value in sl.items():
        if key[1] in ("parent", "daughter") and sf[key] != value:
            raise SystemExit(f"structure mismatch {key}")
    structure = dict(sf)
    structure.update({k: v for k, v in sl.items() if k[1] == "written-local"})

    arms = ["parent", "daughter", "written-local", "written-full"]
    with open(f"{outdir}/candidates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["task_index", "task", "arm", "draw", "checked", "passed", "tokens",
             "ends_brace", "balanced", "rounds"]
        )
        for t in tasks:
            for arm in arms:
                for d in range(8):
                    chk, pas = verdicts[(t, arm, d)]
                    s = structure[(t, arm, d)]
                    w.writerow([tidx[t], t, arm, d, chk, pas, s["tokens"],
                                s["ends_brace"], s["balanced"], s["rounds"]])

    # Same metrics and fallback rules as probes/written/summary.awk.
    header = ["suite", "arm", "tasks", "draws_each", "balanced", "checked",
              "passed", "check_first", "pass_first", "check_brace",
              "check_balanced", "pass_balanced", "any_check", "any_pass"]
    summary = []
    for group in ("all", "core", "kernel"):
        gtasks = [
            t for t in tasks
            if group == "all" or (group == "kernel") == t.startswith("kernel_")
        ]
        for arm in arms:
            total_bal = sum(
                structure[(t, arm, d)]["balanced"] for t in gtasks for d in range(8)
            )
            checked = passed = first_chk = first_pas = 0
            brace_chk = bal_chk = bal_pas = any_chk = any_pas = 0
            for t in gtasks:
                brace = next(
                    (d for d in range(8) if structure[(t, arm, d)]["ends_brace"]), 0
                )
                valid = next(
                    (d for d in range(8) if structure[(t, arm, d)]["balanced"]), 0
                )
                t_chk = t_pas = 0
                for d in range(8):
                    chk, pas = verdicts[(t, arm, d)]
                    checked += chk
                    passed += pas
                    t_chk += chk
                    t_pas += pas
                    if d == 0:
                        first_chk += chk
                        first_pas += pas
                    if d == brace:
                        brace_chk += chk
                    if d == valid:
                        bal_chk += chk
                        bal_pas += pas
                any_chk += int(t_chk > 0)
                any_pas += int(t_pas > 0)
            summary.append([
                group, arm, len(gtasks), 8, total_bal, checked, passed,
                first_chk, first_pas, brace_chk, bal_chk, bal_pas,
                any_chk, any_pas,
            ])
    with open(f"{outdir}/summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(summary)
    for row in summary:
        print(",".join(map(str, row)))


if __name__ == "__main__":
    if len(sys.argv) in (7, 8) and sys.argv[1] == "assemble":
        assemble(*sys.argv[2:])
    elif len(sys.argv) == 8 and sys.argv[1] == "summarize":
        summarize(*sys.argv[2:])
    else:
        raise SystemExit(
            "usage: code_benchmark.py assemble PROMPTS RESPONSES LOCAL FULL OUTDIR [DAUGHTER]\n"
            "       code_benchmark.py summarize OLD_CSV|- LOCAL_CSV FULL_CSV LOCAL_STRUCT FULL_STRUCT OUTDIR"
        )

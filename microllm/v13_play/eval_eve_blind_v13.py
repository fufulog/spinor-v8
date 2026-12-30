"""Independent audit of Eve's 31 blind tasks + zero-leakage blind transfer test of V13 & V13.2."""
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

MICRO = Path(__file__).resolve().parents[1]
REPO = MICRO.parent
EVE_DIR = REPO / "evidence/v13/eve_blind"
OUT = MICRO / "runs/v13_play"

sys.path.insert(0, str(MICRO / "v11"))
sys.path.insert(0, str(MICRO / "v13_play"))

from grounding_grade import grade
from blood_daughter import solve_with_daughter, GEN_CPU


def audit_eve_claims():
    print("=== 1. Independent Native `blood test` Audit of Eve's Saved Passes & Exhaustive Checks ===")
    traces = [json.loads(l) for l in (EVE_DIR / "traces.jsonl").read_text().splitlines() if l.strip()]
    strong = [json.loads(l) for l in (EVE_DIR / "strong.jsonl").read_text().splitlines() if l.strip()]

    # Re-verify every unique (prompt, completion, tests) that Eve marked verdict=='pass' in traces.jsonl
    pass_jobs = {}
    for r in traces:
        if r["verdict"] == "pass":
            k = (r["task"], r["prompt"] + r["completion"], r["tests"])
            pass_jobs[k] = r
    with ThreadPoolExecutor(8) as pool:
        res = list(pool.map(lambda k: (k[0], grade((k[1], k[2]))[0]), pass_jobs.keys()))
    ok = sum(lbl == "PASS" for _, lbl in res)
    print(f"  Eve traces.jsonl claimed unique passes: {len(pass_jobs)} | independently verified PASS: {ok}/{len(pass_jobs)}")

    # Re-verify every row in strong.jsonl
    s_jobs = [(r["task"], r["verdict"], r["prompt"] + r["completion"], r["tests"]) for r in strong]
    with ThreadPoolExecutor(8) as pool:
        s_res = list(pool.map(lambda j: (j[0], j[1], grade((j[2], j[3]))[0]), s_jobs))
    s_agree = sum((ev == "pass") == (lbl == "PASS") for _, ev, lbl in s_res)
    print(f"  Eve strong.jsonl exhaustive rows: {len(strong)} | independent verdict agreement: {s_agree}/{len(strong)}")
    for t, ev, lbl in s_res:
        if (ev == "pass") != (lbl == "PASS"):
            print(f"    MISMATCH {t}: eve={ev} vs ours={lbl}")

    # Verify our bug fixes on Eve's helper_traces.jsonl
    helper_rows = [json.loads(l) for l in (EVE_DIR / "helper_traces.jsonl").read_text().splitlines() if l.strip()]
    sys.path.insert(0, str(MICRO / "v12_push"))
    from general_daughter import predict_general, Decline
    state = json.loads((MICRO / "runs/v12_push/daughter_v2.json").read_text())
    fixed_checks = []
    for r in helper_rows:
        if r["task"] in ("bad_vars", "bool_sub", "sub_h") or "q - z" in r["prompt"] or ("bool" in r["prompt"] and "-" in r["prompt"]):
            try:
                out = predict_general(r["prompt"], state)
                fixed_checks.append((r["task"], "ACCEPTED", out["body"].strip()))
            except Decline as e:
                fixed_checks.append((r["task"], "DECLINED", str(e)))
    if fixed_checks:
        print("  Post-fix helper checks on Eve's adversarial probes:")
        for item in fixed_checks[:8]:
            print("   ", item)
    return traces, strong


def extract_31_blind_tasks(traces, strong):
    """Extract 1 clean canonical non-dictated prompt + test per Eve task (preferring bare -> spec -> sib -> two -> dictate)."""
    by_t = defaultdict(list)
    for r in traces:
        by_t[r["task"]].append(r)
    strong_tests = {}
    for r in strong:
        strong_tests[r["task"]] = r["tests"]

    pref_order = ["bare", "spec", "sib", "two", "dictate", "skel"]
    tasks = []
    for t in sorted(by_t):
        sub = by_t[t]
        chosen = None
        for st in pref_order:
            cand = [r for r in sub if r["style"] == st]
            if cand:
                chosen = cand[0]
                break
        if chosen is None:
            chosen = sub[0]
        tasks.append(dict(
            task=t,
            style=chosen["style"],
            prompt=chosen["prompt"],
            tests=chosen["tests"],
            strong_tests=strong_tests.get(t),
        ))
    return tasks


def eval_ckpt_on_eve(name, ckpt, tasks):
    t0 = perf_counter()
    print(f"\n==================== BLIND EVE 31-TASK TRANSFER: {name} ====================", flush=True)
    # 1. Greedy 1-shot
    def run_g(t):
        cmd = [
            str(GEN_CPU), "--load", str(ckpt), "--prompt", t["prompt"],
            "--temp", "0.0", "--top-p", "0.92", "--rep-pen", "1.0",
            "--seed", "42", "--max-tokens", "240", "--stop-brace",
        ]
        body = subprocess.check_output(cmd, timeout=60).decode("utf-8", "replace")
        if not body.endswith("\n"): body += "\n"
        lbl, _ = grade((t["prompt"] + body, t["tests"]))
        slbl = grade((t["prompt"] + body, t["strong_tests"]))[0] if (lbl == "PASS" and t["strong_tests"]) else "-"
        return dict(lbl=lbl, slbl=slbl, body=body)

    with ThreadPoolExecutor(8) as pool:
        g_res = list(pool.map(run_g, tasks))

    # 2. Spinor + Blood Daughter (12 samples, neural-first ordering, no TDD cheat — pure Eve prompt!)
    d_res = []
    for t in tasks:
        r = solve_with_daughter(ckpt, t["prompt"], t["tests"], n_samples=12, workers=6, use_tdd_wave=False)
        slbl = "-"
        if r["passed_public"] and t["strong_tests"]:
            slbl = grade((t["prompt"] + r["body"], t["strong_tests"]))[0]
        r["slbl"] = slbl
        d_res.append(r)

    g_pass = d_pass = 0
    rows = []
    for t, gr, dr in zip(tasks, g_res, d_res):
        gp = (gr["lbl"] == "PASS")
        dp = dr["passed_public"]
        g_pass += gp
        d_pass += dp
        if gp or dp:
            print(f"  PASS {t['task']:<16} [{t['style']:<7}] | greedy={gr['lbl']:<9} (strong={gr['slbl']}) | daughter={'PASS' if dp else 'FAIL':<4} (strong={dr['slbl']}) | {dr['route']}")
        rows.append(dict(task=t["task"], style=t["style"], greedy=gr, daughter=dr))

    dt = perf_counter() - t0
    print(f"  TOTAL [{name}] ({dt:.1f}s): greedy={g_pass}/31  Spinor+Daughter={d_pass}/31", flush=True)
    return dict(name=name, seconds=round(dt, 1), greedy_pass=g_pass, daughter_pass=d_pass, rows=rows)


def main():
    traces, strong = audit_eve_claims()
    tasks = extract_31_blind_tasks(traces, strong)
    print(f"\nExtracted {len(tasks)} canonical blind Eve tasks (styles: { {s: sum(t['style']==s for t in tasks) for s in sorted({t['style'] for t in tasks})} })")

    ckpts = [
        ("V12_bal_s17", MICRO / "runs/v12/train/balanced_s17/model.bin"),
        ("V13_Grok_41M", MICRO / "runs/v13_play/v13_grok_41m/model.bin"),
        ("V13_2_Grok_41M", MICRO / "runs/v13_play/v13_2_grok_41m/model.bin"),
    ]
    out = [eval_ckpt_on_eve(name, ckpt, tasks) for name, ckpt in ckpts]
    (OUT / "eve_31_blind_transfer.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {OUT / 'eve_31_blind_transfer.json'}")

    # Print exact generated bodies of every NEW blind Eve task solved by V13 / V13.2 for manual bug audit!
    v12_solved = {r["task"] for r in out[0]["rows"] if r["daughter"]["passed_public"]}
    print("\n=== MANUAL BUG AUDIT OF NEWLY SOLVED BLIND EVE TASKS (V13 / V13.2 vs V12) ===")
    for model_res in out[1:]:
        print(f"\n--- {model_res['name']} newly solved (not solved by V12_bal_s17) ---")
        for r in model_res["rows"]:
            if r["daughter"]["passed_public"] and r["task"] not in v12_solved:
                print(f"  [{r['task']} | {r['style']} | {r['daughter']['route']}]")
                for ln in r["daughter"]["body"].splitlines():
                    print("    " + ln)


if __name__ == "__main__":
    main()

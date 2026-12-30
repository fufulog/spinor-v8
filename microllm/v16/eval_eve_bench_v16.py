"""Exact apples-to-apples evaluation on Eve's archived Round 3 benchmarks:
  - 88 Old-Bench prompts (evidence/v15/eve_round3/v15_traces.jsonl)
  - 32 Harder-Task prompts (evidence/v15/eve_round3/v15_new_tasks.jsonl)
Uses 5-way sharded GPU kv_blood_gpu (`think 8x2` + `16x1` w/ `--no-early-stop` for true D_all/D_c)
and native `blood test . --timeout=2` against Eve's exact `strong` held-out tests.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
ROOT = MICRO.parent
EVE_OLD = ROOT / "evidence/v15/eve_round3/v15_traces.jsonl"
EVE_NEW = ROOT / "evidence/v15/eve_round3/v15_new_tasks.jsonl"

sys.path.insert(0, str(MICRO / "v16"))
import eval_v16_diversity as ev16_div
import run_v16_rlvr as rl16


def native_grade(prompt: str, draft: str, tests: str) -> bool:
    src = prompt + draft.rstrip() + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory(prefix="eve_v16_") as td:
        tdp = Path(td)
        (tdp / "package.blood").write_text('Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n')
        (tdp / "a.blood").write_text(src)
        try:
            p = subprocess.run(
                ["blood", "test", ".", "--timeout=2"],
                cwd=td, capture_output=True, text=True, timeout=60,
            )
        except subprocess.TimeoutExpired:
            return False
        out = p.stdout + p.stderr
        m = re.search(r"passed=(\d+) failed=(\d+)", out)
        return p.returncode == 0 and m is not None and int(m[1]) > 0 and int(m[2]) == 0


def eval_split(ckpt: Path, rows, label: str, workers: int = 5):
    jobs = [{"id": f"{i}:{r['bench']}:{r['task']}:{r['style']}", "prompt": r["prompt"], "tests": r["dev"]}
            for i, r in enumerate(rows)]
    by_id = {j["id"]: r for j, r in zip(jobs, rows)}

    t0 = time.perf_counter()
    tr_82 = ev16_div.run_batch(ckpt, jobs, branches=8, rounds=2, temp=0.0, no_early_stop=False, workers=workers)
    t_82 = time.perf_counter() - t0

    t1 = time.perf_counter()
    tr_16 = ev16_div.run_batch(ckpt, jobs, branches=16, rounds=1, temp=0.0, no_early_stop=True, workers=workers)
    t_16 = time.perf_counter() - t1

    # Native strong-test verification in parallel for every dev-passing draft
    def grade_82(tr):
        r = by_id[tr["id"]]
        dev_ok = tr["status"] == "PASS"
        strong_ok = native_grade(r["prompt"], tr["best_draft"], r["strong"]) if dev_ok else False
        return (tr["id"], r["task"], r["style"], dev_ok, strong_ok, tr.get("solved_round", -1))

    def grade_16(tr):
        r = by_id[tr["id"]]
        turns = tr.get("turns", [])
        all_d = [t["draft"] for t in turns]
        pass_d = [t["draft"] for t in turns if t["check_ok"] and t["test_ok"]]
        d_all = rl16.mean_pairwise_jaccard_dist(all_d) if all_d else 0.0
        d_cor = rl16.mean_pairwise_jaccard_dist(pass_d) if len(pass_d) >= 2 else None
        uniq = len({rl16.skeleton_key(d) for d in pass_d}) if pass_d else None
        g1_dev = bool(turns and turns[0]["check_ok"] and turns[0]["test_ok"])
        g1_str = native_grade(r["prompt"], turns[0]["draft"], r["strong"]) if g1_dev else False
        p16_dev = bool(pass_d)
        p16_str = native_grade(r["prompt"], pass_d[0], r["strong"]) if p16_dev else False
        return (tr["id"], r["task"], r["style"], g1_dev, g1_str, p16_dev, p16_str, d_all, d_cor, uniq)

    with ThreadPoolExecutor(max_workers=8) as ex:
        g82 = list(ex.map(grade_82, tr_82))
        g16 = list(ex.map(grade_16, tr_16))

    d_all_list = [x[7] for x in g16]
    d_cor_list = [x[8] for x in g16 if x[8] is not None]
    uniq_list = [x[9] for x in g16 if x[9] is not None]

    res = {
        "n": len(rows),
        "g1_dev": sum(x[3] for x in g16),
        "g1_strong": sum(x[4] for x in g16),
        "p16_dev": sum(x[5] for x in g16),
        "p16_strong": sum(x[6] for x in g16),
        "kv8x2_dev": sum(x[3] for x in g82),
        "kv8x2_strong": sum(x[4] for x in g82),
        "kv8x2_rescues_strong": sum(1 for x in g82 if x[4] and x[5] > 0),
        "D_all": round(sum(d_all_list) / max(1, len(d_all_list)), 4),
        "D_correct": round(sum(d_cor_list) / max(1, len(d_cor_list)), 4) if d_cor_list else 0.0,
        "n_dc": len(d_cor_list),
        "uniq_ast_solved": round(sum(uniq_list) / max(1, len(uniq_list)), 2) if uniq_list else 0.0,
        "solved_8x2_strong": sorted({f"{x[1]}[{x[2]}]" for x in g82 if x[4]}),
        "solved_16x1_strong": sorted({f"{x[1]}[{x[2]}]" for x in g16 if x[6]}),
        "wall_8x2_s": round(t_82, 1),
        "wall_16x1_s": round(t_16, 1),
    }
    print(f"  [{label:8s} n={res['n']:2d}] g1={res['g1_dev']}/{res['g1_strong']}  "
          f"16x1={res['p16_dev']}/{res['p16_strong']}  "
          f"8x2={res['kv8x2_dev']}/{res['kv8x2_strong']} (resc={res['kv8x2_rescues_strong']}) | "
          f"D_all={res['D_all']:.3f}  D_c={res['D_correct']:.3f} (n={res['n_dc']})  "
          f"uniqAST={res['uniq_ast_solved']:.2f} | {res['wall_8x2_s']}+{res['wall_16x1_s']}s", flush=True)
    if label == "hard32":
        print(f"    hard32 solved 8x2 strong:  {res['solved_8x2_strong']}", flush=True)
        print(f"    hard32 solved 16x1 strong: {res['solved_16x1_strong']}", flush=True)
    return res


def main():
    old_rows = [json.loads(l) for l in open(EVE_OLD) if l.strip()]
    new_rows = [json.loads(l) for l in open(EVE_NEW) if l.strip()]
    args = sys.argv[1:]
    pairs = [(args[i], Path(args[i + 1])) for i in range(0, len(args), 2)]
    for tag, ckpt in pairs:
        print(f"\n================ EVE ARCHIVED BENCH (88 + 32): {tag} ================", flush=True)
        out = {
            "tag": tag,
            "ckpt": str(ckpt),
            "old88": eval_split(ckpt, old_rows, "old88"),
            "hard32": eval_split(ckpt, new_rows, "hard32"),
        }
        out_p = MICRO / f"runs/v16/eve_bench_{tag}.json"
        out_p.write_text(json.dumps(out, indent=2))
        print(f"  Saved {out_p.relative_to(MICRO)}", flush=True)


if __name__ == "__main__":
    main()

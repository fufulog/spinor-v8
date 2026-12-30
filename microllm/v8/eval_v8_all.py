"""Full apples-to-apples evaluator for Spinor-V8-12L-27M checkpoints using 5-way sharded
CUDA-graph FP16 `runs/v8/build/kv_blood_gpu_v8`:
  - UNSEEN_RICH_12 (hidden_tests, D_all, D_c, uniqAST)
  - Suite-16 (hidden_tests, D_all, D_c, uniqAST)
  - Eve-31 canonical (D_all, D_c, uniqAST, live KV rescues)
  - Eve Archived 88 Old-Bench + 32 Hard Tasks (native `blood test . --timeout=2` on exact `strong` tests)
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
GPU_BIN = MICRO / "runs/v8/build/kv_blood_gpu_v8"
EVE_R1 = ROOT / "evidence/v13/eve_blind/traces.jsonl"
EVE_OLD = ROOT / "evidence/v15/eve_round3/v15_traces.jsonl"
EVE_NEW = ROOT / "evidence/v15/eve_round3/v15_new_tasks.jsonl"

sys.path.insert(0, str(MICRO / "v14"))
sys.path.insert(0, str(MICRO / "v15"))
sys.path.insert(0, str(MICRO / "v16"))
import eval_v14_kvloop as ev14
import eval_v15_all as ev15
import run_v16_rlvr as rl16


def _run_shard(ckpt: Path, indexed_jobs, branches: int, rounds: int, temp: float, no_early_stop: bool):
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        in_p = tdp / "in.jsonl"
        out_p = tdp / "out.jsonl"
        in_p.write_text("".join(json.dumps(j) + "\n" for _, j in indexed_jobs))
        cmd = [
            str(GPU_BIN), "--load", str(ckpt), "--micro-dir", str(MICRO),
            "--batch-jsonl", str(in_p), "--out-jsonl", str(out_p),
            "--branches", str(branches), "--rounds", str(rounds),
            "--temp", str(temp), "--max-tokens", "600", "--seed", "42",
        ]
        if no_early_stop:
            cmd.append("--no-early-stop")
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        rows = [json.loads(l) for l in open(out_p) if l.strip()]
        assert len(rows) == len(indexed_jobs), f"shard len mismatch {len(rows)} != {len(indexed_jobs)}"
        return [(idx, row) for (idx, _), row in zip(indexed_jobs, rows)]


def run_batch(ckpt: Path, jobs, branches: int, rounds: int, temp: float = 0.0, no_early_stop: bool = False, workers: int = 6):
    n_w = max(1, min(workers, len(jobs)))
    if n_w == 1:
        return [r for _, r in _run_shard(ckpt, list(enumerate(jobs)), branches, rounds, temp, no_early_stop)]
    shards = [[] for _ in range(n_w)]
    for i, j in enumerate(jobs):
        shards[i % n_w].append((i, j))
    out = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=n_w) as ex:
        futs = [ex.submit(_run_shard, ckpt, sh, branches, rounds, temp, no_early_stop) for sh in shards if sh]
        for f in futs:
            for idx, row in f.result():
                out[idx] = row
    return out


def native_grade(prompt: str, draft: str, tests: str) -> bool:
    src = prompt + draft.rstrip() + "\n\n" + tests + "\n"
    with tempfile.TemporaryDirectory(prefix="v8_eval_") as td:
        tdp = Path(td)
        (tdp / "package.blood").write_text('Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n')
        (tdp / "a.blood").write_text(src)
        try:
            p = subprocess.run(["blood", "test", ".", "--timeout=2"], cwd=td, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            return False
        out = p.stdout + p.stderr
        m = re.search(r"passed=(\d+) failed=(\d+)", out)
        return p.returncode == 0 and m is not None and int(m[1]) > 0 and int(m[2]) == 0


def diversity_stats(traces, hidden_map=None):
    p1 = p16 = h1 = h16 = chk1 = chk16 = 0
    d_all_v, d_cor_v, uniq_v = [], [], []
    solved_names = []
    for tr in traces:
        turns = tr.get("turns", [])
        if not turns:
            continue
        all_d = [t["draft"] for t in turns]
        pass_d = [t["draft"] for t in turns if t["check_ok"] and t["test_ok"]]
        if turns[0]["check_ok"]:
            chk1 += 1
        if any(t["check_ok"] for t in turns):
            chk16 += 1
        d_all_v.append(rl16.mean_pairwise_jaccard_dist(all_d))
        if len(pass_d) >= 2:
            d_cor_v.append(rl16.mean_pairwise_jaccard_dist(pass_d))
        if turns[0]["check_ok"] and turns[0]["test_ok"]:
            p1 += 1
            if hidden_map is None or ev15.verify_hidden(hidden_map[tr["id"]]["prompt"], turns[0]["draft"], hidden_map[tr["id"]]["hid_tests"]):
                h1 += 1
        if pass_d:
            p16 += 1
            uniq_v.append(len({rl16.skeleton_key(d) for d in pass_d}))
            if hidden_map is None:
                h16 += 1
                solved_names.append(tr["id"])
            elif ev15.verify_hidden(hidden_map[tr["id"]]["prompt"], pass_d[0], hidden_map[tr["id"]]["hid_tests"]):
                h16 += 1
                solved_names.append(tr["id"])
    return {
        "chk_1": chk1, "chk_16": chk16,
        "pub_1": p1, "pub_16": p16, "true_1": h1, "true_16": h16, "n": len(traces),
        "D_all": round(sum(d_all_v) / max(1, len(d_all_v)), 4),
        "D_correct": round(sum(d_cor_v) / max(1, len(d_cor_v)), 4),
        "n_dc": len(d_cor_v),
        "uniq_ast_solved": round(sum(uniq_v) / max(1, len(uniq_v)), 2),
        "solved_16": solved_names,
    }


def eval_eve_split(ckpt: Path, rows, label: str):
    jobs = [{"id": f"{i}:{r['bench']}:{r['task']}:{r['style']}", "prompt": r["prompt"], "tests": r["dev"]}
            for i, r in enumerate(rows)]
    by_id = {j["id"]: r for j, r in zip(jobs, rows)}
    tr_82 = run_batch(ckpt, jobs, branches=8, rounds=2, temp=0.0, no_early_stop=False)
    tr_16 = run_batch(ckpt, jobs, branches=16, rounds=1, temp=0.0, no_early_stop=True)

    def grade_82(tr):
        r = by_id[tr["id"]]
        dev_ok = tr["status"] == "PASS"
        strong_ok = native_grade(r["prompt"], tr["best_draft"], r["strong"]) if dev_ok else False
        return (r["task"], r["style"], dev_ok, strong_ok, tr.get("solved_round", -1))

    def grade_16(tr):
        r = by_id[tr["id"]]
        turns = tr.get("turns", [])
        all_d = [t["draft"] for t in turns]
        pass_d = [t["draft"] for t in turns if t["check_ok"] and t["test_ok"]]
        d_all = rl16.mean_pairwise_jaccard_dist(all_d) if all_d else 0.0
        d_cor = rl16.mean_pairwise_jaccard_dist(pass_d) if len(pass_d) >= 2 else None
        uniq = len({rl16.skeleton_key(d) for d in pass_d}) if pass_d else None
        g1_chk = bool(turns and turns[0]["check_ok"])
        g1_dev = bool(turns and turns[0]["check_ok"] and turns[0]["test_ok"])
        g1_str = native_grade(r["prompt"], turns[0]["draft"], r["strong"]) if g1_dev else False
        p16_dev = bool(pass_d)
        p16_str = native_grade(r["prompt"], pass_d[0], r["strong"]) if p16_dev else False
        return (r["task"], r["style"], g1_chk, g1_dev, g1_str, p16_dev, p16_str, d_all, d_cor, uniq)

    with ThreadPoolExecutor(max_workers=8) as ex:
        g82 = list(ex.map(grade_82, tr_82))
        g16 = list(ex.map(grade_16, tr_16))

    d_all_list = [x[7] for x in g16]
    d_cor_list = [x[8] for x in g16 if x[8] is not None]
    uniq_list = [x[9] for x in g16 if x[9] is not None]
    res = {
        "n": len(rows),
        "g1_chk": sum(x[2] for x in g16),
        "g1_dev": sum(x[3] for x in g16),
        "g1_strong": sum(x[4] for x in g16),
        "p16_dev": sum(x[5] for x in g16),
        "p16_strong": sum(x[6] for x in g16),
        "kv8x2_dev": sum(x[2] for x in g82),
        "kv8x2_strong": sum(x[3] for x in g82),
        "kv8x2_rescues_strong": sum(1 for x in g82 if x[3] and x[4] > 0),
        "D_all": round(sum(d_all_list) / max(1, len(d_all_list)), 4),
        "D_correct": round(sum(d_cor_list) / max(1, len(d_cor_list)), 4) if d_cor_list else 0.0,
        "n_dc": len(d_cor_list),
        "uniq_ast_solved": round(sum(uniq_list) / max(1, len(uniq_list)), 2) if uniq_list else 0.0,
        "solved_8x2_strong": sorted({f"{x[0]}[{x[1]}]" for x in g82 if x[3]}),
    }
    print(f"  [{label:8s} n={res['n']:2d}] chk1={res['g1_chk']}  g1={res['g1_dev']}/{res['g1_strong']}  "
          f"16x1={res['p16_dev']}/{res['p16_strong']}  8x2={res['kv8x2_dev']}/{res['kv8x2_strong']} (resc={res['kv8x2_rescues_strong']}) | "
          f"D_all={res['D_all']:.3f}  D_c={res['D_correct']:.3f} (n={res['n_dc']})  uAST={res['uniq_ast_solved']:.2f}", flush=True)
    if label == "hard32":
        print(f"    hard32 solved 8x2 strong: {res['solved_8x2_strong']}", flush=True)
    return res


def eval_ckpt(tag: str, ckpt: Path, include_eve_archived: bool = True):
    t0 = time.perf_counter()
    print(f"\n================ SPINOR-V8 FULL EVAL: {tag} ================", flush=True)
    res = {"tag": tag, "ckpt": str(ckpt)}

    # 1. UNSEEN_RICH_12
    rich_map = {t["name"]: t for t in ev15.UNSEEN_RICH_12}
    rich_jobs = [{"id": t["name"], "prompt": t["prompt"], "tests": t["pub_tests"]} for t in ev15.UNSEEN_RICH_12]
    tr_r16 = run_batch(ckpt, rich_jobs, branches=16, rounds=1, temp=0.0, no_early_stop=True)
    st_r = diversity_stats(tr_r16, rich_map)
    tr_r82 = run_batch(ckpt, rich_jobs, branches=8, rounds=2, temp=0.0, no_early_stop=False)
    pub82, hid82, nm82 = ev15.eval_hidden_rows(rich_map, tr_r82)
    st_r["kv8x2_pub"] = pub82; st_r["kv8x2_true"] = hid82; st_r["kv8x2_solved"] = nm82
    res["rich12"] = st_r
    print(f"  [Rich-12] chk1={st_r['chk_1']}/12  g1={st_r['true_1']}/12  16x1={st_r['true_16']}/12  8x2={hid82}/12 | "
          f"D_all={st_r['D_all']:.3f}  D_c={st_r['D_correct']:.3f} (n={st_r['n_dc']})  uAST={st_r['uniq_ast_solved']:.2f} | solved={st_r['solved_16']}", flush=True)

    # 2. Suite-16
    s16_map = {t["name"]: {"prompt": t["prompt"], "hid_tests": t["hidden"]} for t in ev14.SUITE_16}
    s16_jobs = [{"id": t["name"], "prompt": t["prompt"], "tests": t["public"]} for t in ev14.SUITE_16]
    tr_s16 = run_batch(ckpt, s16_jobs, branches=16, rounds=1, temp=0.0, no_early_stop=True)
    st_s = diversity_stats(tr_s16, s16_map)
    tr_s82 = run_batch(ckpt, s16_jobs, branches=8, rounds=2, temp=0.0, no_early_stop=False)
    sp82, sh82, _ = ev15.eval_hidden_rows(s16_map, tr_s82)
    st_s["kv8x2_pub"] = sp82; st_s["kv8x2_true"] = sh82
    res["suite16"] = st_s
    print(f"  [Suite16] chk1={st_s['chk_1']}/16  g1={st_s['true_1']}/16  16x1={st_s['true_16']}/16  8x2={sh82}/16 | "
          f"D_all={st_s['D_all']:.3f}  D_c={st_s['D_correct']:.3f} (n={st_s['n_dc']})  uAST={st_s['uniq_ast_solved']:.2f}", flush=True)

    # 3. Eve-31 canonical
    eve_seen = {}
    for line in open(EVE_R1):
        r = json.loads(line)
        t = r["task"]
        if t in eve_seen or "b'" in (r.get("tests") or ""):
            continue
        eve_seen[t] = {"id": t, "prompt": r["prompt"], "tests": r.get("tests") or ""}
    eve_jobs = list(eve_seen.values())
    tr_e16 = run_batch(ckpt, eve_jobs, branches=16, rounds=1, temp=0.0, no_early_stop=True)
    st_e = diversity_stats(tr_e16, None)
    tr_e82 = run_batch(ckpt, eve_jobs, branches=8, rounds=2, temp=0.0, no_early_stop=False)
    ep82 = sum(1 for r in tr_e82 if r["status"] == "PASS")
    resc82 = sum(1 for r in tr_e82 if r["status"] == "PASS" and r["solved_round"] > 0)
    st_e["kv8x2_pass"] = ep82; st_e["kv8x2_rescues"] = resc82
    res["eve31"] = st_e
    print(f"  [Eve-31 ] chk1={st_e['chk_1']}/31  g1={st_e['pub_1']}/31  16x1={st_e['pub_16']}/31  8x2={ep82}/31 (resc={resc82}) | "
          f"D_all={st_e['D_all']:.3f}  D_c={st_e['D_correct']:.3f} (n={st_e['n_dc']})  uAST={st_e['uniq_ast_solved']:.2f}", flush=True)

    if include_eve_archived:
        old_rows = [json.loads(l) for l in open(EVE_OLD) if l.strip()]
        new_rows = [json.loads(l) for l in open(EVE_NEW) if l.strip()]
        res["eve_old88"] = eval_eve_split(ckpt, old_rows, "old88")
        res["eve_hard32"] = eval_eve_split(ckpt, new_rows, "hard32")

    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_p = MICRO / f"runs/v8/eval_{tag}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"  Saved {out_p.relative_to(MICRO)} in {res['elapsed_s']}s", flush=True)
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    fast = "--no-eve88" in args
    args = [a for a in args if a != "--no-eve88"]
    for i in range(0, len(args), 2):
        eval_ckpt(args[i], Path(args[i + 1]), include_eve_archived=not fast)

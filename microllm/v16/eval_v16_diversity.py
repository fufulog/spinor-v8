"""Measure pass@1, pass@16, 8x2 KV feedback, AND Karouzos et al. (2604.16027) quality-filtered
AST-trigram Jaccard diversity (D_all, D_correct, unique passing AST skeletons) across checkpoints.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
ROOT = MICRO.parent
GPU_BIN = MICRO / "runs/v15/build/kv_blood_gpu"
EVE_R1 = ROOT / "evidence/v13/eve_blind/traces.jsonl"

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
            "--temp", str(temp), "--max-tokens", "800", "--seed", "42",
        ]
        if no_early_stop:
            cmd.append("--no-early-stop")
        subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
        rows = [json.loads(l) for l in open(out_p) if l.strip()]
        assert len(rows) == len(indexed_jobs), f"shard len mismatch {len(rows)} != {len(indexed_jobs)}"
        return [(idx, row) for (idx, _), row in zip(indexed_jobs, rows)]


def run_batch(ckpt: Path, jobs, branches: int, rounds: int, temp: float = 0.0, no_early_stop: bool = False, workers: int = 5):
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


def diversity_stats(traces, hidden_map=None):
    """Compute pass@1, pass@16 (and hidden-verified), D_all, D_correct (D_c), unique passing ASTs."""
    p1 = p16 = h1 = h16 = 0
    d_all_v, d_cor_v, uniq_v = [], [], []
    solved_names = []
    for tr in traces:
        turns = tr.get("turns", [])
        if not turns:
            continue
        all_d = [t["draft"] for t in turns]
        pass_d = [t["draft"] for t in turns if t["check_ok"] and t["test_ok"]]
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
            else:
                # Check first passing draft on hidden tests (strictly no peeking at hidden tests!)
                if ev15.verify_hidden(hidden_map[tr["id"]]["prompt"], pass_d[0], hidden_map[tr["id"]]["hid_tests"]):
                    h16 += 1
                    solved_names.append(tr["id"])
    return {
        "pub_1": p1, "pub_16": p16, "true_1": h1, "true_16": h16, "n": len(traces),
        "D_all": round(sum(d_all_v) / max(1, len(d_all_v)), 4),
        "D_correct": round(sum(d_cor_v) / max(1, len(d_cor_v)), 4),
        "n_dc": len(d_cor_v),
        "uniq_ast_solved": round(sum(uniq_v) / max(1, len(uniq_v)), 2),
        "solved_16": solved_names,
    }


def eval_ckpt(tag: str, ckpt: Path):
    t0 = time.perf_counter()
    print(f"\n================ DIVERSITY & PASS@K EVAL: {tag} ================")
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
    print(f"  [Rich-12] g1={st_r['true_1']}/12  16x1={st_r['true_16']}/12  8x2={hid82}/12 | "
          f"D_all={st_r['D_all']:.3f}  D_c={st_r['D_correct']:.3f} (n={st_r['n_dc']})  uniqAST={st_r['uniq_ast_solved']:.2f} | solved={st_r['solved_16']}")

    # 2. Suite-16
    s16_map = {t["name"]: {"prompt": t["prompt"], "hid_tests": t["hidden"]} for t in ev14.SUITE_16}
    s16_jobs = [{"id": t["name"], "prompt": t["prompt"], "tests": t["public"]} for t in ev14.SUITE_16]
    tr_s16 = run_batch(ckpt, s16_jobs, branches=16, rounds=1, temp=0.0, no_early_stop=True)
    st_s = diversity_stats(tr_s16, s16_map)
    tr_s82 = run_batch(ckpt, s16_jobs, branches=8, rounds=2, temp=0.0, no_early_stop=False)
    sp82, sh82, _ = ev15.eval_hidden_rows(s16_map, tr_s82)
    st_s["kv8x2_pub"] = sp82; st_s["kv8x2_true"] = sh82
    res["suite16"] = st_s
    print(f"  [Suite16] g1={st_s['true_1']}/16  16x1={st_s['true_16']}/16  8x2={sh82}/16 | "
          f"D_all={st_s['D_all']:.3f}  D_c={st_s['D_correct']:.3f} (n={st_s['n_dc']})  uniqAST={st_s['uniq_ast_solved']:.2f}")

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
    print(f"  [Eve-31 ] g1={st_e['pub_1']}/31  16x1={st_e['pub_16']}/31  8x2={ep82}/31 (rescues={resc82}) | "
          f"D_all={st_e['D_all']:.3f}  D_c={st_e['D_correct']:.3f} (n={st_e['n_dc']})  uniqAST={st_e['uniq_ast_solved']:.2f}")

    res["elapsed_s"] = round(time.perf_counter() - t0, 1)
    out_p = MICRO / f"runs/v16/div_eval_{tag}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"  Saved {out_p.relative_to(MICRO)} in {res['elapsed_s']}s")
    return res


def main():
    pairs = []
    args = sys.argv[1:]
    for i in range(0, len(args), 2):
        pairs.append((args[i], Path(args[i + 1])))
    if not pairs:
        pairs = [
            ("v15_2", MICRO / "runs/v15_2/v15_2_grokrich_41m/model.bin"),
            ("v16_multi_ast", MICRO / "runs/v16/v16_multi_ast_41m/model.bin"),
        ]
    for tag, ckpt in pairs:
        eval_ckpt(tag, ckpt)


if __name__ == "__main__":
    main()

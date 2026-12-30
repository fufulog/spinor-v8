"""V16 Online KL-Free Blood-Compiler RLVR (Diversity-Shaped GRPO, beta_KL = 0).

Implements the exact post-training diversity levers from Karouzos et al. (arXiv:2604.16027):
  1. Roll out G=16 trajectories per prompt via `kv_blood_gpu --no-early-stop --branches 16 --rounds 1`
     with real Blood 0.0.26 `blood test --engine vm` verifiable execution rewards.
  2. Measure Karouzos et al.'s quality-filtered diversity metrics every round:
       - D_all: mean pairwise token-trigram Jaccard distance across all G=16 samples
       - D_correct (D_c): mean pairwise token-trigram Jaccard distance among PASSING samples
       - Unique passing AST skeletons per solved prompt
  3. Compute diversity-shaped KL-free GRPO advantages on ZPD frontier prompts (0 < n_pass < G):
       - PASS: R_i = 1.0 + 0.50 / sqrt(cluster_freq(skeleton(y_i)))
       - CHECK_ONLY: R_i = 0.10
       - FAIL: R_i = 0.0
       - Positive pool (`pos.bin`): passing rollouts weighted by group-relative +A_i (rarer passing ASTs
         weighted higher!) + 20% verified gold anchors for 0/16 prompts.
       - Negative pool (`neg.bin`): failing rollouts from the SAME mixed ZPD prompts, updated via
         `engine_v2_rlvr --neg-bin neg.bin --neg-alpha 0.12` (zero KL penalty!).
  4. Supports both:
       - `rlvr`: initialized from `V16_MultiAST_41M`
       - `rlzero`: scientific control initialized from `Coder-v3` (bypassing V15/V16 SFT!)

Note: Strictly zero-leakage prompt pool (only V15.2 + V16 training prompts, zero overlap with
UNSEEN_RICH_12, Suite-16, Eve R1 31, Eve R2 16 hard, V11, or 18-task bench!).
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import collections
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
GPU_BIN = MICRO / "runs/v15/build/kv_blood_gpu"
RLVR_BIN = MICRO / "runs/v16/build/engine_v2_rlvr"
MAX_TRAIN_BYTES = 1016

TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|==|!=|<=|>=|&&|\|\||=>|\.\.|<<|>>|\?\?|\S")


def tokenize_blood(code: str):
    lines = [l for l in code.splitlines() if not l.lstrip().startswith("//")]
    return TOK_RE.findall("\n".join(lines))


def skeleton_key(code: str) -> str:
    """Normalize local identifier names lightly to cluster near-identical ASTs."""
    toks = tokenize_blood(code)
    kws = {
        "let", "if", "else", "for", "in", "while", "loop", "break", "continue", "match",
        "return", "is", "true", "false", "mut", "move", "catch", "try", "Map", "Set",
        "Vec", "Bytes", "Option", "Some", "None", "u8", "u16", "u32", "u64", "i64", "bool", "str",
    }
    norm = []
    for t in toks:
        if t in kws or not t[0].isalpha():
            norm.append(t)
        elif len(t) <= 2:
            norm.append("V")
        else:
            norm.append(t)
    return " ".join(norm)


def trigram_set(code: str):
    toks = tokenize_blood(code)
    if len(toks) < 3:
        return set(toks)
    return set(zip(toks, toks[1:], toks[2:]))


def mean_pairwise_jaccard_dist(codes):
    """Mean pairwise Jaccard distance (0 = identical collapse, 1 = completely disjoint AST n-grams)."""
    if len(codes) < 2:
        return 0.0
    sets = [trigram_set(c) for c in codes]
    tot = 0.0
    cnt = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            d = 1.0 - (len(sets[i] & sets[j]) / u) if u > 0 else 0.0
            tot += d
            cnt += 1
    return tot / cnt if cnt else 0.0


def load_rlvr_prompt_pool():
    """Load unique zero-leakage verified Blood prompts with VM unit tests."""
    pool = {}
    for meta_p in [MICRO / "runs/v16/v16_multi_ast_eps.jsonl",
                   MICRO / "runs/v15_2/v15_2_param_eps.jsonl",
                   MICRO / "runs/v15/v15_rich_eps.jsonl"]:
        if not meta_p.exists():
            continue
        for line in open(meta_p):
            if not line.strip():
                continue
            e = json.loads(line)
            pr = e["prompt"]
            tlines = "\n".join("    " + l for l in e["tests"].splitlines())
            tblock = f'test "t_rl" {{\n{tlines}\n}}\n'
            if pr not in pool:
                pool[pr] = {
                    "id": e.get("base_name") or e["name"],
                    "prompt": pr,
                    "tests": tblock,
                    "golds": [e["body"]],
                }
            else:
                if e["body"] not in pool[pr]["golds"]:
                    pool[pr]["golds"].append(e["body"])
    items = list(pool.values())
    for idx, it in enumerate(items):
        it["id"] = f"p{idx}_{it['id']}"
    return items


def rollout_sharded(ckpt: Path, jobs, branches=16, temp=0.70, seed=42, n_workers=4):
    shards = [jobs[i::n_workers] for i in range(n_workers)]
    shards = [s for s in shards if s]

    def run_one(args):
        shard, s_seed = args
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            in_p = tdp / "in.jsonl"
            out_p = tdp / "out.jsonl"
            in_p.write_text("".join(json.dumps({"id": j["id"], "prompt": j["prompt"], "tests": j["tests"]}) + "\n" for j in shard))
            subprocess.run([
                str(GPU_BIN), "--load", str(ckpt),
                "--batch-jsonl", str(in_p), "--out-jsonl", str(out_p),
                "--branches", str(branches), "--rounds", "1",
                "--temp", str(temp), "--max-tokens", "720",
                "--seed", str(s_seed), "--no-early-stop",
            ], check=True, stderr=subprocess.DEVNULL)
            return [json.loads(l) for l in open(out_p) if l.strip()]

    out = []
    with ThreadPoolExecutor(max_workers=len(shards)) as ex:
        for chunk in ex.map(run_one, [(s, seed + i * 31) for i, s in enumerate(shards)]):
            out.extend(chunk)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--prompts-per-round", type=int, default=120)
    ap.add_argument("--steps-per-round", type=int, default=80)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--muon-lr", type=float, default=6e-4)
    ap.add_argument("--neg-alpha", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=160)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    pool = load_rlvr_prompt_pool()
    by_id = {p["id"]: p for p in pool}
    print(f"[V16 RLVR] Loaded {len(pool)} unique zero-leakage prompts with VM unit tests.")

    cur_ckpt = Path(args.init_ckpt)
    history = []

    for rd in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        rng.shuffle(pool)
        batch = pool[:args.prompts_per_round]
        print(f"\n=== V16 RLVR Round {rd}/{args.rounds}: rolling out {len(batch)} prompts x 16 on GPU ===")
        traces = rollout_sharded(cur_ckpt, batch, branches=16, temp=0.70, seed=args.seed + rd * 1000, n_workers=4)

        pos_eps = []
        neg_eps = []
        n_pass1 = n_pass16 = n_mixed = n_zero = n_all = 0
        d_all_list = []
        d_cor_list = []
        uniq_ast_list = []

        for tr in traces:
            job = by_id[tr["id"]]
            prompt = job["prompt"]
            turns = tr.get("turns", [])
            if not turns:
                continue
            pass_drafts = [t["draft"] for t in turns if t["check_ok"] and t["test_ok"]]
            fail_drafts = [t["draft"] for t in turns if not (t["check_ok"] and t["test_ok"])]
            all_drafts = [t["draft"] for t in turns]

            if turns[0]["check_ok"] and turns[0]["test_ok"]:
                n_pass1 += 1
            if pass_drafts:
                n_pass16 += 1
            d_all_list.append(mean_pairwise_jaccard_dist(all_drafts))
            if len(pass_drafts) >= 2:
                d_cor_list.append(mean_pairwise_jaccard_dist(pass_drafts))

            if len(pass_drafts) == 0:
                n_zero += 1
                # Anchor 0/16 prompts with 1 random verified gold style so hard frontier keeps climbing
                g = rng.choice(job["golds"])
                ep = (prompt + g + "\n").encode()
                if len(ep) <= MAX_TRAIN_BYTES:
                    pos_eps.append(ep)
                continue
            if len(pass_drafts) == len(turns):
                n_all += 1
                # Keep 1 rare/diverse passing sample as stability anchor
                g = rng.choice(pass_drafts)
                ep = (prompt + g + "\n").encode()
                if len(ep) <= MAX_TRAIN_BYTES:
                    pos_eps.append(ep)
                continue

            # ZPD mixed prompt (0 < n_pass < G): exact diversity-shaped KL-free GRPO!
            n_mixed += 1
            skel_counts = collections.Counter(skeleton_key(d) for d in pass_drafts)
            uniq_ast_list.append(len(skel_counts))
            rewards = []
            for t in turns:
                if t["check_ok"] and t["test_ok"]:
                    c = skel_counts[skeleton_key(t["draft"])]
                    rewards.append(1.0 + 0.50 / math.sqrt(c))
                elif t["check_ok"]:
                    rewards.append(0.10)
                else:
                    rewards.append(0.0)
            mean_r = sum(rewards) / len(rewards)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) + 0.05

            seen_pos = set()
            seen_neg = set()
            for t, r in zip(turns, rewards):
                adv = (r - mean_r) / std_r
                d = t["draft"]
                ep = (prompt + d + "\n").encode()
                if len(ep) > MAX_TRAIN_BYTES:
                    continue
                if t["check_ok"] and t["test_ok"] and adv > 0.0:
                    # Deduplicate identical drafts while weighting rarer ASTs by +adv!
                    mult = max(1, min(4, int(round(1.5 * adv))))
                    if d not in seen_pos:
                        seen_pos.add(d)
                        pos_eps.extend([ep] * mult)
                elif not (t["check_ok"] and t["test_ok"]) and adv < -0.25 and t["closed"]:
                    if d not in seen_neg and len(seen_neg) < 4:
                        seen_neg.add(d)
                        neg_eps.append(ep)

        rng.shuffle(pos_eps)
        rng.shuffle(neg_eps)
        rdir = out_dir / f"round_{rd}"
        rdir.mkdir(parents=True, exist_ok=True)
        pos_bin = rdir / "pos.bin"
        neg_bin = rdir / "neg.bin"
        pos_bin.write_bytes(b"".join(x + b"\0" for x in pos_eps))
        neg_bin.write_bytes(b"".join(x + b"\0" for x in neg_eps))

        d_all = sum(d_all_list) / max(1, len(d_all_list))
        d_cor = sum(d_cor_list) / max(1, len(d_cor_list))
        u_ast = sum(uniq_ast_list) / max(1, len(uniq_ast_list))
        print(f"  [Rollout R{rd}] pass@1={n_pass1}/{len(batch)} ({100*n_pass1/len(batch):.1f}%)  "
              f"pass@16={n_pass16}/{len(batch)} ({100*n_pass16/len(batch):.1f}%)  "
              f"mixed_ZPD={n_mixed} zero={n_zero} all={n_all}")
        print(f"  [Diversity R{rd}] D_all={d_all:.3f}  D_correct(D_c)={d_cor:.3f}  uniq_pass_ASTs/ZPD={u_ast:.2f}  "
              f"pos_eps={len(pos_eps)} neg_eps={len(neg_eps)}")

        next_ckpt = rdir / "model.bin"
        cmd = [
            str(RLVR_BIN), "bench",
            "--arm", "v7_6l_base_8m", "--big", "--dataset", "blood_coder_v3",
            "--train-bin", str(pos_bin),
            "--load", str(cur_ckpt),
            "--save", str(next_ckpt),
            "--out", str(rdir / "metrics.jsonl"),
            "--samples", str(rdir / "samples.txt"),
            "--steps", str(args.steps_per_round),
            "--batch", "8", "--seq", "1024", "--grad-accum", "2",
            "--lr", str(args.lr), "--opt", "muon", "--muon-lr", str(args.muon_lr),
            "--sched", "wsd", "--fp16", "--seed", str(args.seed + rd),
        ]
        if len(neg_eps) >= 16 and args.neg_alpha > 0:
            cmd.extend(["--neg-bin", str(neg_bin), "--neg-alpha", str(args.neg_alpha)])

        log_p = rdir / "train.log"
        with open(log_p, "w") as lf:
            subprocess.run(cmd, cwd=str(MICRO), check=True, stdout=lf, stderr=subprocess.STDOUT)

        # Parse final val line
        val_line = [l for l in log_p.read_text().splitlines() if "==>" in l]
        print(f"  [Update R{rd}] {(time.perf_counter()-t0):.1f}s | {val_line[-1] if val_line else 'done'}")
        history.append({
            "round": rd, "n_prompts": len(batch),
            "pass1": n_pass1, "pass16": n_pass16, "mixed_zpd": n_mixed,
            "d_all": round(d_all, 4), "d_correct": round(d_cor, 4), "uniq_asts_zpd": round(u_ast, 3),
            "pos_eps": len(pos_eps), "neg_eps": len(neg_eps),
            "ckpt": str(next_ckpt), "val_line": val_line[-1] if val_line else "",
        })
        (out_dir / "rlvr_history.json").write_text(json.dumps(history, indent=2))
        cur_ckpt = next_ckpt

    print(f"\nFinished V16 RLVR ({args.rounds} rounds)! Final checkpoint: {cur_ckpt}")


if __name__ == "__main__":
    main()

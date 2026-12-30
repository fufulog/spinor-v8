#!/usr/bin/env python3
"""V8-12L-27M Fresh-Frontier KL-Free Blood-Compiler RLVR (Diversity-Shaped GRPO).

Runs iterative online rollouts on `data/v8_fresh_zpd_240.jsonl` (240 brand-new
compositional Blood tasks across 8 families, zero overlap with SFT or held-out
benchmarks) via `kv_blood_gpu_v8` (16 rollouts/prompt, live Blood 0.0.26 VM
grading), selects true ZPD prompts (0 < n_pass < 16), shapes rewards by
inverse-sqrt AST skeleton rarity to prevent D_c collapse, and updates
`v8_12l_d256_f896_ng65k` with body-masked KL-free GRPO + weak negative contrast
(`--neg-bin`) + blood_v5 replay (`--dataset blood_coder_v3`).
"""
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
GPU_BIN = MICRO / "runs/v8/build/kv_blood_gpu_v8"
ENGINE_BIN = MICRO / "runs/v8/build/engine_v8"
FRESH_POOL = MICRO / "data/v8_fresh_zpd_240.jsonl"
MAX_TRAIN_BYTES = 960

BLOOD_KEYWORDS = {
    "fn", "pub", "priv", "let", "if", "else", "while", "for", "in", "loop",
    "match", "return", "break", "continue", "true", "false", "is", "mut",
    "move", "struct", "enum", "type", "import", "namespace", "test", "assert",
    "u8", "u16", "u32", "u64", "i64", "f64", "bool", "str", "Vec", "Option",
    "Map", "Set", "Some", "None", "Ok", "Err", "Bytes", "std", "fail", "catch",
    "try", "defer", "errdefer",
}
TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|==|!=|<=|>=|&&|\|\||\.\.=|\.\.|\?\?|->|=>|[^\s]")


def tokenize_blood(code: str):
    return TOK_RE.findall(code)


def skeleton_key(code: str) -> str:
    toks = tokenize_blood(code)
    out = []
    vmap = {}
    for t in toks:
        if t in BLOOD_KEYWORDS or not (t[0].isalpha() or t[0] == "_"):
            out.append("N" if t.isdigit() else t)
        else:
            if t not in vmap:
                vmap[t] = f"v{len(vmap)}"
            out.append(vmap[t])
    return " ".join(out)


def trigram_set(code: str):
    toks = tokenize_blood(code)
    if len(toks) < 3:
        return set(toks)
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


def mean_pairwise_jaccard_dist(codes):
    if len(codes) < 2:
        return 0.0
    sets = [trigram_set(c) for c in codes]
    tot = 0.0
    cnt = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            tot += (1.0 - len(sets[i] & sets[j]) / u) if u else 0.0
            cnt += 1
    return tot / cnt if cnt else 0.0


def load_fresh_pool(pool_path: Path):
    items = []
    for line in open(pool_path):
        if not line.strip():
            continue
        e = json.loads(line)
        items.append({
            "id": e["id"],
            "family": e.get("family", "fresh"),
            "prompt": e["prompt"],
            "tests": e["tests"] if e["tests"].endswith("\n") else (e["tests"] + "\n"),
            "ref": e["ref"],
        })
    return items


def rollout_sharded(ckpt: Path, jobs, branches=16, temp=0.70, seed=42, n_workers=6):
    shards = [jobs[i::n_workers] for i in range(n_workers)]
    shards = [s for s in shards if s]

    def run_one(args):
        shard, s_seed = args
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            in_p = tdp / "in.jsonl"
            out_p = tdp / "out.jsonl"
            in_p.write_text("".join(
                json.dumps({"id": j["id"], "prompt": j["prompt"], "tests": j["tests"]}) + "\n"
                for j in shard
            ))
            subprocess.run([
                str(GPU_BIN), "--load", str(ckpt), "--micro-dir", str(MICRO),
                "--batch-jsonl", str(in_p), "--out-jsonl", str(out_p),
                "--branches", str(branches), "--rounds", "1",
                "--temp", str(temp), "--max-tokens", "512",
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
    ap.add_argument("--pool", default=str(FRESH_POOL))
    ap.add_argument("--arm", default="v8_12l_d256_f896_ng65k")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--prompts-per-round", type=int, default=120)
    ap.add_argument("--steps-per-round", type=int, default=45)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--muon-lr", type=float, default=5e-4)
    ap.add_argument("--neg-alpha", type=float, default=0.10)
    ap.add_argument("--anchor-zero-frac", type=float, default=0.25,
                    help="Fraction of 0/16 frontier prompts to weakly anchor with verified ref (0.0 = pure on-policy)")
    ap.add_argument("--temp", type=float, default=0.72)
    ap.add_argument("--seed", type=int, default=208)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    pool = load_fresh_pool(Path(args.pool))
    by_id = {p["id"]: p for p in pool}
    print(f"[V8 RLVR] Loaded {len(pool)} fresh verified Blood tasks from {args.pool} (arm={args.arm})", flush=True)

    cur_ckpt = Path(args.init_ckpt)
    history = []

    for rd in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        rng.shuffle(pool)
        batch = pool[:args.prompts_per_round]
        print(f"\n=== V8 RLVR Round {rd}/{args.rounds}: rolling out {len(batch)} fresh prompts x 16 on GPU ===", flush=True)
        traces = rollout_sharded(cur_ckpt, batch, branches=16, temp=args.temp, seed=args.seed + rd * 1000, n_workers=6)

        pos_eps = []
        neg_eps = []
        n_pass1 = n_pass16 = n_mixed = n_zero = n_all = 0
        fam_stats = collections.defaultdict(lambda: [0, 0, 0])  # [n, p1, p16]
        d_all_list = []
        d_cor_list = []
        uniq_ast_list = []

        for tr in traces:
            job = by_id[tr["id"]]
            fam = job["family"]
            prompt = job["prompt"]
            turns = tr.get("turns", [])
            if not turns:
                continue
            pass_drafts = [t["draft"] for t in turns if t["check_ok"] and t["test_ok"]]
            all_drafts = [t["draft"] for t in turns]

            fam_stats[fam][0] += 1
            if turns[0]["check_ok"] and turns[0]["test_ok"]:
                n_pass1 += 1
                fam_stats[fam][1] += 1
            if pass_drafts:
                n_pass16 += 1
                fam_stats[fam][2] += 1
            d_all_list.append(mean_pairwise_jaccard_dist(all_drafts))
            if len(pass_drafts) >= 2:
                d_cor_list.append(mean_pairwise_jaccard_dist(pass_drafts))

            if len(pass_drafts) == 0:
                n_zero += 1
                # Optional light gold anchor only on a subset of 0/16 frontier tasks so model can break into hard families
                if args.anchor_zero_frac > 0 and rng.random() < args.anchor_zero_frac:
                    ep = (prompt + job["ref"]).encode()
                    if len(ep) <= MAX_TRAIN_BYTES:
                        pos_eps.append(ep)
                continue
            if len(pass_drafts) == len(turns):
                n_all += 1
                # Keep 1 passing draw as stability anchor (don't waste steps over-sharpening solved tasks)
                g = rng.choice(pass_drafts)
                ep = (prompt + g + "\n").encode()
                if len(ep) <= MAX_TRAIN_BYTES:
                    pos_eps.append(ep)
                continue

            # True ZPD mixed prompt (0 < n_pass < 16): diversity-shaped KL-free GRPO!
            n_mixed += 1
            skel_counts = collections.Counter(skeleton_key(d) for d in pass_drafts)
            uniq_ast_list.append(len(skel_counts))
            rewards = []
            for t in turns:
                if t["check_ok"] and t["test_ok"]:
                    c = skel_counts[skeleton_key(t["draft"])]
                    rewards.append(1.0 + 0.55 / math.sqrt(c))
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
        fam_str = " ".join(f"{k}:{v[2]}/{v[0]}" for k, v in sorted(fam_stats.items()))
        print(f"  [Rollout R{rd}] pass@1={n_pass1}/{len(batch)} ({100*n_pass1/len(batch):.1f}%)  "
              f"pass@16={n_pass16}/{len(batch)} ({100*n_pass16/len(batch):.1f}%)  "
              f"mixed_ZPD={n_mixed} zero={n_zero} all={n_all}", flush=True)
        print(f"  [Diversity R{rd}] D_all={d_all:.3f}  D_c={d_cor:.3f}  uniq_AST/ZPD={u_ast:.2f}  "
              f"pos_eps={len(pos_eps)} neg_eps={len(neg_eps)}", flush=True)
        print(f"  [Families R{rd}] {fam_str}", flush=True)

        if len(pos_eps) < 16:
            print(f"  [WARN] Too few positive episodes ({len(pos_eps)}), stopping early.", flush=True)
            break

        next_ckpt = rdir / "model.bin"
        cmd = [
            str(ENGINE_BIN), "bench",
            "--arm", args.arm, "--dataset", "blood_coder_v3",
            "--train-bin", str(pos_bin),
            "--load", str(cur_ckpt),
            "--save", str(next_ckpt),
            "--out", str(rdir / "metrics.jsonl"),
            "--samples", str(rdir / "samples.txt"),
            "--steps", str(args.steps_per_round),
            "--batch", "4", "--seq", "1024", "--grad-accum", "4",
            "--lr", str(args.lr), "--opt", "muon", "--muon-lr", str(args.muon_lr),
            "--sched", "wsd", "--fp16", "--seed", str(args.seed + rd),
        ]
        if len(neg_eps) >= 16 and args.neg_alpha > 0:
            cmd.extend(["--neg-bin", str(neg_bin), "--neg-alpha", str(args.neg_alpha)])

        log_p = rdir / "train.log"
        with open(log_p, "w") as lf:
            subprocess.run(cmd, cwd=str(MICRO), check=True, stdout=lf, stderr=subprocess.STDOUT)

        val_line = [l for l in log_p.read_text().splitlines() if "==>" in l]
        print(f"  [Update R{rd}] {(time.perf_counter()-t0):.1f}s | {val_line[-1] if val_line else 'done'}", flush=True)
        history.append({
            "round": rd, "n_prompts": len(batch),
            "pass1": n_pass1, "pass16": n_pass16, "mixed_zpd": n_mixed,
            "zero": n_zero, "all": n_all,
            "d_all": round(d_all, 4), "d_correct": round(d_cor, 4), "uniq_asts_zpd": round(u_ast, 3),
            "families": {k: {"n": v[0], "p1": v[1], "p16": v[2]} for k, v in sorted(fam_stats.items())},
            "pos_eps": len(pos_eps), "neg_eps": len(neg_eps),
            "ckpt": str(next_ckpt), "val_line": val_line[-1] if val_line else "",
        })
        (out_dir / "rlvr_history.json").write_text(json.dumps(history, indent=2))
        cur_ckpt = next_ckpt

    print(f"\nFinished V8 RLVR ({len(history)} rounds)! Final checkpoint: {cur_ckpt}", flush=True)


if __name__ == "__main__":
    main()

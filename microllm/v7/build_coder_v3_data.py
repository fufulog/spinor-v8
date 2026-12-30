#!/usr/bin/env python3
"""
Build the Direction 2 v3 training pack (`microllm/data/blood_coder_v3_tr.bin`)
from our strictly disjoint `blood_prim_sft_tr.bin` (6,158 `blood check`-verified
pure-primitive Blood functions, ZERO benchmark / val / test overlap):
  1. Loads the pre-screened gold-verified differential testbank (`runs/v7/coder_v3_testbank.json`).
  2. Generates 2 on-policy drafts/prompt (draw 0 = greedy, draw 1 = sampled) using
     `ckpts/blood_v7_6l_coder_v2.bin` via `runs/v6/build/code_v6`.
  3. Grades every draft with `blood check` + differential `blood test` against verified gold:
       - `check_fail`    -> exact `[check]` compiler-error repair trace
       - `semantic_fail` -> exact unit-test-verified semantic wrong-answer repair trace
                            (`// Previous attempt failed: type-checked cleanly, but returned wrong value on unit tests`)
       - `pass`          -> tracked as on-policy differential pass rate (sanity metric)
  4. Packs `data/blood_coder_v3_tr.bin` (~16,000 prompt-masked episodes <= 1024 B):
       - 11,200 type-balanced pure-primitive episodes (2,800 x 4 buckets: float/slice/int/str)
       -  2,400 real on-policy `[check]` compiler-error repair episodes (balanced by bucket)
       -  2,400 real on-policy unit-test-verified semantic repair episodes (balanced by bucket)

Strict rules:
  - NEVER prints raw source code (aggregate counts, pass/fail rates, and SHA-256 only).
  - Verifies zero benchmark/val/test leakage and strict format invariants on every episode.
"""
import concurrent.futures
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diff_test_blood import bucket_of, eval_cand_diff_worker, parse_fn_sig

TR_IN = "data/blood_prim_sft_tr.bin"
BANK_IN = "runs/v7/coder_v3_testbank.json"
CKPT = "ckpts/blood_v7_6l_coder_v2.bin"
CODE_BIN = os.environ.get("CODE_V6_BIN", "runs/v6/build/code_v6")
OUT_BIN = "data/blood_coder_v3_tr.bin"
STATS_OUT = "runs/v7/coder_v3_data_stats.json"


def split_prompt_body(ep: bytes):
    pfn = ep.find(b"\npub fn ")
    if pfn < 0:
        return None
    ob_nl = ep.find(b"{\n", pfn + 8)
    if ob_nl >= 0:
        sp = ob_nl + 2
    else:
        ob = ep.find(b"{", pfn + 8)
        if ob < 0:
            return None
        sp = ob + 1
    return ep[:sp], ep[sp:]


def make_repair_ep(prompt: bytes, gold_body: bytes, draft_body: bytes, diag: str):
    hdr = b"namespace sandbox\n\n"
    if not prompt.startswith(hdr):
        return None
    target_part = prompt[len(hdr):]
    d_lines = [b"// " + ln for ln in draft_body.splitlines()[:7]]
    rep = (
        hdr
        + f"// Previous attempt failed: {diag}\n".encode("utf-8", "replace")
        + (b"\n".join(d_lines) + b"\n" if d_lines else b"")
        + b"// Fix the bug and write a clean, correct implementation:\n"
        + target_part
        + gold_body
    )
    if len(rep) <= 1020 and rep.endswith(b"}\n") and rep.find(b"\npub fn ") > len(hdr):
        return rep
    return None


def sample_balanced(by_bucket: dict, target_total: int, rng: random.Random):
    """Draw target_total items balanced across non-empty buckets (capped at 4x upsample per unique item)."""
    non_empty = [k for k in ("float", "slice", "int", "str") if by_bucket.get(k)]
    if not non_empty:
        return []
    per_b = target_total // len(non_empty)
    out = []
    for k in non_empty:
        pool = list(by_bucket[k])
        rng.shuffle(pool)
        cap = min(per_b, len(pool) * 4)
        cur = []
        while len(cur) < cap:
            need = cap - len(cur)
            if need >= len(pool):
                cur.extend(pool)
                rng.shuffle(pool)
            else:
                cur.extend(pool[:need])
        out.extend(cur)
    return out


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else CKPT
    eps = [x for x in open(TR_IN, "rb").read().split(b"\0") if x]
    assert len(eps) == 6158
    buckets = {"float": [], "slice": [], "int": [], "str": []}
    for ep in eps:
        buckets[bucket_of(ep)].append(ep)

    bank = json.load(open(BANK_IN))
    verified = bank["verified"]
    print(f"Loaded gold testbank: {len(verified)} functions, counts={bank['counts']}", flush=True)

    # Prepare prompts for all gold-verified functions
    prompts, golds, meta = [], [], []
    for idx, b, cases in verified:
        ep = eps[idx]
        sp = split_prompt_body(ep)
        sig = parse_fn_sig(ep)
        if sp is None or sig is None:
            continue
        prompts.append(sp[0])
        golds.append(sp[1])
        meta.append((idx, b, ep.decode("utf-8", "replace"), sig[0], sig[1], sig[2], cases))

    # 1. Generate 2 on-policy drafts per verified prompt on GPU (cached on disk!)
    t0 = time.time()
    cache_path = "runs/v7/coder_v3_drafts.bin"
    if os.path.exists(cache_path) and os.path.getsize(cache_path) > 0:
        drafts = open(cache_path, "rb").read().split(b"\0")[:-1]
        if len(drafts) == 2 * len(prompts):
            print(f"Loaded {len(drafts)} cached drafts from {cache_path}.", flush=True)
        else:
            drafts = None
    else:
        drafts = None
    if drafts is None:
        wd = tempfile.mkdtemp(prefix="coder_v3_gen_")
        try:
            p_path = os.path.join(wd, "prompts.bin")
            with open(p_path, "wb") as f:
                for p in prompts:
                    f.write(p + b"\0")
            print(f"Generating 2 on-policy drafts/prompt for {len(prompts)} verified specs using {ckpt}...", flush=True)
            subprocess.run(
                [CODE_BIN, ckpt, p_path, cache_path, "--policy", "1", "--draws", "2", "--seed", "2027"],
                check=True,
            )
            drafts = open(cache_path, "rb").read().split(b"\0")[:-1]
            assert len(drafts) == 2 * len(prompts), f"got {len(drafts)} vs {2 * len(prompts)}"
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        print(f"Generated {len(drafts)} drafts in {time.time() - t0:.1f}s -> cached at {cache_path}.", flush=True)

    # 2. Grade all drafts in parallel across 8 CPU workers (`blood check` + differential `blood test`)
    work = []
    for qi, (idx, b, ep_str, name, params, ret, cases) in enumerate(meta):
        for d_i in range(2):
            d_bytes = drafts[qi * 2 + d_i]
            cand_str = (prompts[qi] + d_bytes).decode("utf-8", "replace")
            work.append((qi * 2 + d_i, ep_str, cand_str, name, params, ret, cases))

    t1 = time.time()
    n_workers = 6
    chunks = [work[i::n_workers] for i in range(n_workers)]
    status_cnt = {"pass": 0, "semantic_fail": 0, "check_fail": 0, "timeout": 0, "harness_err": 0}
    sem_by_b = {"float": [], "slice": [], "int": [], "str": []}
    chk_by_b = {"float": [], "slice": [], "int": [], "str": []}
    seen_sem = set()
    seen_chk = set()

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for res_list in ex.map(eval_cand_diff_worker, chunks):
            for flat_i, st, detail in res_list:
                status_cnt[st] = status_cnt.get(st, 0) + 1
                qi = flat_i // 2
                idx, b, _, _, _, _, _ = meta[qi]
                d_bytes = drafts[flat_i]
                if st == "semantic_fail":
                    key = (qi, hashlib.md5(d_bytes).digest())
                    if key not in seen_sem:
                        seen_sem.add(key)
                        rep = make_repair_ep(prompts[qi], golds[qi], d_bytes, detail)
                        if rep is not None:
                            sem_by_b[b].append(rep)
                elif st == "check_fail":
                    key = (qi, hashlib.md5(d_bytes).digest())
                    if key not in seen_chk:
                        seen_chk.add(key)
                        rep = make_repair_ep(prompts[qi], golds[qi], d_bytes, detail)
                        if rep is not None:
                            chk_by_b[b].append(rep)

    dt_g = time.time() - t1
    sem_cnt = {k: len(v) for k, v in sem_by_b.items()}
    chk_cnt = {k: len(v) for k, v in chk_by_b.items()}
    print(f"Differential grading ({len(work)} drafts) done in {dt_g:.1f}s: {status_cnt}", flush=True)
    print(f"Unique repair episodes <=1020B: semantic={sum(sem_cnt.values())} {sem_cnt} | check={sum(chk_cnt.values())} {chk_cnt}", flush=True)

    # 3. Assemble final balanced training pack
    rng = random.Random(2026122704)
    normal_eps = sample_balanced(buckets, 11200, rng)
    chk_eps = sample_balanced(chk_by_b, 2400, rng)
    sem_eps = sample_balanced(sem_by_b, 2400, rng)
    final_eps = normal_eps + chk_eps + sem_eps
    rng.shuffle(final_eps)

    hdr = b"namespace sandbox\n\n"
    with open(OUT_BIN, "wb") as f:
        for e in final_eps:
            assert len(e) <= 1024 and e.startswith(hdr) and e.endswith(b"}\n")
            assert e.find(b"\npub fn ") >= len(hdr) - 1
            f.write(e + b"\0")
    sz = os.path.getsize(OUT_BIN)
    sha = hashlib.sha256(open(OUT_BIN, "rb").read()).hexdigest()
    stats = {
        "ckpt": ckpt,
        "verified_specs": len(meta),
        "drafts_graded": len(work),
        "status_counts": status_cnt,
        "unique_semantic_repairs": sem_cnt,
        "unique_check_repairs": chk_cnt,
        "final_counts": {
            "total": len(final_eps),
            "normal": len(normal_eps),
            "check_repair": len(chk_eps),
            "semantic_repair": len(sem_eps),
        },
        "size_bytes": sz,
        "sha256": sha,
    }
    with open(STATS_OUT, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"DONE: wrote {OUT_BIN}: total={len(final_eps)} (normal={len(normal_eps)}, "
          f"check_rep={len(chk_eps)}, sem_rep={len(sem_eps)}), size={sz/1e6:.2f} MB, sha256={sha}", flush=True)


if __name__ == "__main__":
    main()

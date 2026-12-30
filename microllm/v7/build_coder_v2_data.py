#!/usr/bin/env python3
"""
Build the Direction 2 v2 training pack (`microllm/data/blood_prim_bal_tr.bin`)
purely from our strictly disjoint `blood_prim_sft_tr.bin` (6,158 `blood check`-
verified pure-primitive Blood functions, ZERO benchmark / val / test overlap):
  1. Type-stratified balancing across the 4 natural buckets:
       float (f32/f64), slice/Vec (non-str), int (non-str), str/other
     so numeric/f32/slice functions are not drowned 4.5:1 by string helpers.
  2. Real ON-POLICY compiler-error repair traces:
     Generates 1 greedy draft per stratified training prompt using
     `ckpts/blood_v7_6l_prim_mix_800.bin` via `runs/v6/build/code_v6`, runs
     `blood check` on CPU, and for every draft that FAILS `blood check`, builds
     an exact prompt-masked repair episode pairing the real `[check]` diagnostic
     + failed draft with the verified gold body.

Strict rules:
  - NEVER prints raw source code (aggregate counts & hashes only).
  - Every output episode is verified <= 1024 bytes, starts with
    "namespace sandbox\\n\\n", contains "\\npub fn " + "{", and ends with "}\\n".
"""
import concurrent.futures
import hashlib
import os
import random
import shutil
import subprocess
import tempfile

TR_IN = "data/blood_prim_sft_tr.bin"
CKPT = "ckpts/blood_v7_6l_prim_mix_800.bin"
CODE_BIN = "runs/v6/build/code_v6"
OUT_BIN = "data/blood_prim_bal_tr.bin"
PKG_TOML = 'Package {\n    name: "sandbox"\n    version: "0.1.0"\n}\n'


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


def bucket_of(ep: bytes) -> str:
    has_str = b"str" in ep
    has_float = (b"f32" in ep) or (b"f64" in ep)
    has_slice = (b": [" in ep) or (b"Vec<" in ep)
    has_int = any(t in ep for t in (b"u64", b"i64", b"u8", b"i32", b"u32"))
    if has_float:
        return "float"
    if has_slice and not has_str:
        return "slice"
    if has_int and not has_str:
        return "int"
    return "str"


def check_batch_worker(items):
    """Run `blood check` per item in an isolated sandbox dir; return failed (idx, diag)."""
    wd = tempfile.mkdtemp(prefix="rft_chk_")
    fails = []
    n_pass = 0
    try:
        with open(os.path.join(wd, "package.blood"), "w") as f:
            f.write(PKG_TOML)
        mpath = os.path.join(wd, "main.blood")
        for idx, prompt, draft in items:
            with open(mpath, "wb") as f:
                f.write(prompt + draft + b"\n")
            r = subprocess.run(["blood", "check"], cwd=wd, capture_output=True, text=True)
            if r.returncode == 0:
                n_pass += 1
            else:
                lines = [ln.strip() for ln in (r.stderr + "\n" + r.stdout).splitlines() if ln.strip()]
                diag = (lines[0] if lines else "compile error")[:120]
                fails.append((idx, diag))
    finally:
        shutil.rmtree(wd, ignore_errors=True)
    return n_pass, fails


def main():
    eps = [x for x in open(TR_IN, "rb").read().split(b"\0") if x]
    assert len(eps) == 6158
    buckets = {"float": [], "slice": [], "int": [], "str": []}
    for ep in eps:
        buckets[bucket_of(ep)].append(ep)
    print("Input buckets:", {k: len(v) for k, v in buckets.items()}, flush=True)

    # 1. Select 1,600 stratified training prompts (400 per bucket) for on-policy drafts
    rng = random.Random(2026122702)
    sel_eps = []
    for k in ("float", "slice", "int", "str"):
        pool = list(buckets[k])
        rng.shuffle(pool)
        sel_eps.extend(pool[:400])

    prompts, golds = [], []
    for ep in sel_eps:
        sp = split_prompt_body(ep)
        assert sp is not None
        prompts.append(sp[0])
        golds.append(sp[1])

    wd = tempfile.mkdtemp(prefix="rft_gen_")
    try:
        p_path = os.path.join(wd, "prompts.bin")
        r_path = os.path.join(wd, "drafts.bin")
        with open(p_path, "wb") as f:
            for p in prompts:
                f.write(p + b"\0")
        print(f"Generating 1 greedy on-policy draft for {len(prompts)} stratified training specs...", flush=True)
        subprocess.run([CODE_BIN, CKPT, p_path, r_path, "--policy", "1", "--draws", "1", "--seed", "777"], check=True)
        drafts = open(r_path, "rb").read().split(b"\0")[:-1]
        assert len(drafts) == len(prompts)
    finally:
        shutil.rmtree(wd, ignore_errors=True)

    # 2. Check all 1,600 on-policy drafts with `blood check` on 4 CPU workers
    work = [(i, prompts[i], drafts[i]) for i in range(len(prompts))]
    chunks = [work[i::4] for i in range(4)]
    tot_pass = 0
    all_fails = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for n_pass, fails in ex.map(check_batch_worker, chunks):
            tot_pass += n_pass
            all_fails.extend(fails)
    print(f"On-policy check on {len(prompts)} train specs: passed={tot_pass} ({100*tot_pass/len(prompts):.1f}%), failed={len(all_fails)}", flush=True)

    # 3. Build verified compiler-repair episodes <= 1020 bytes
    hdr = b"namespace sandbox\n\n"
    repair_eps = []
    for idx, diag in all_fails:
        p = prompts[idx]
        g = golds[idx]
        d = drafts[idx]
        if not p.startswith(hdr):
            continue
        target_part = p[len(hdr):]
        d_lines = [b"// " + ln for ln in d.splitlines()[:6]]
        rep = (
            hdr
            + f"// Previous attempt failed: {diag}\n".encode("utf-8", "replace")
            + (b"\n".join(d_lines) + b"\n" if d_lines else b"")
            + b"// Fix the bug and write a clean, correct implementation:\n"
            + target_part
            + g
        )
        if len(rep) <= 1020 and rep.endswith(b"}\n") and rep.find(b"\npub fn ") > len(hdr):
            repair_eps.append(rep)
    print(f"Built {len(repair_eps)} verified on-policy compiler-repair episodes (all <= 1020 B).", flush=True)

    # 4. Type-stratified balancing: target 3,200 per bucket (12,800 normal) + ~2,000 repair (x2 if <1000)
    balanced = []
    TARGET = 3200
    for k in ("float", "slice", "int", "str"):
        pool = list(buckets[k])
        rng.shuffle(pool)
        out_k = []
        while len(out_k) < TARGET:
            need = TARGET - len(out_k)
            if need >= len(pool):
                out_k.extend(pool)
                rng.shuffle(pool)
            else:
                out_k.extend(pool[:need])
        balanced.extend(out_k)

    # Include repair episodes at ~15% share (2,200 draws)
    rep_pool = list(repair_eps)
    rng.shuffle(rep_pool)
    rep_draws = []
    REP_TARGET = min(2200, len(rep_pool) * 3) if rep_pool else 0
    while len(rep_draws) < REP_TARGET:
        need = REP_TARGET - len(rep_draws)
        rep_draws.extend(rep_pool[:need])
        rng.shuffle(rep_pool)

    final_eps = balanced + rep_draws
    rng.shuffle(final_eps)
    with open(OUT_BIN, "wb") as f:
        for e in final_eps:
            assert len(e) <= 1024 and e.startswith(hdr) and e.endswith(b"}\n")
            assert e.find(b"\npub fn ") >= len(hdr) - 1
            f.write(e + b"\0")
    sz = os.path.getsize(OUT_BIN)
    sha = hashlib.sha256(open(OUT_BIN, "rb").read()).hexdigest()
    print(f"DONE: wrote {OUT_BIN}: total={len(final_eps)} (normal={len(balanced)}, repair={len(rep_draws)}), "
          f"size={sz/1e6:.2f} MB, sha256={sha}", flush=True)


if __name__ == "__main__":
    main()

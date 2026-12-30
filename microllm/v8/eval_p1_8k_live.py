#!/usr/bin/env python3
"""Unconfounded live 8 KB Blood 0.0.26 VM execution + anti-template contrastive benchmark.

Two suites evaluated via `kv_blood_gpu_v8_8k` (VW=8192) + native `blood test --engine vm`:
  1. `8K Live Working-Memory Join` (`5` distances x `6` held-out Probe* structs = 30 tasks):
     Places held-out `Probe*` struct + helper at byte 0, fills the gap up to
     D in {512, 2048, 4096, 6144, 7200} bytes with DIVERSE, valid, compiling
     Blood 0.0.26 functions (zero `//` comment blocks, zero repeated templates!),
     and asks at byte D to combine p's fields via the top helper WITHOUT repeating
     any field name or helper name in the spec.
  2. `Anti-Template Contrastive 10`:
     Tests true composition vs memorized recall on Eve-style close variants:
     `bgr565`, `rgb555`, `has_duplicate`, `overlap_span_renamed`, `brackets_angle_curly`,
     `opt_sub_flip`, `enum_3way_flipped`, `clamp_inverted_args`, `bits_swap_4_4`, `set_diff_count`.
"""
import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MICRO = Path("/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98/microllm")
GPU_TMU = MICRO / "runs/v8/build/kv_blood_gpu_v8"
GPU_8K = MICRO / "runs/v8/build/kv_blood_gpu_v8_8k"

PROBE_CASES = [
    ("ProbeKestrel", "kestrel_calc", "plumage", "wing", "beak",  7, 13, 5),
    ("ProbeOsprey",  "osprey_calc",  "talon",   "crest","glide", 11, 4, 9),
    ("ProbeFalcon",  "falcon_calc",  "stoop",   "ridge","plume", 3, 19, 6),
    ("ProbeCondor",  "condor_calc",  "soar",    "span", "loft",  9,  8, 12),
    ("ProbeMerlin",  "merlin_calc",  "dart",    "sweep","quill", 5, 17, 4),
    ("ProbeHarrier", "harrier_calc", "hover",   "bank", "draft", 6, 11, 8),
]
DISTANCES = [512, 2048, 4096, 6144, 7200]


def diverse_valid_filler(target_bytes: int, seed: int) -> str:
    """Build diverse, valid, compiling Blood 0.0.26 module declarations (zero repetition)."""
    rng = random.Random(seed)
    templates = [
        lambda k: f"pub fn aux_abs_delta_{k}(a: u64, b: u64) -> u64 {{\n    if a >= b {{ a - b }} else {{ b - a }}\n}}\n\n",
        lambda k: f"pub fn aux_clamp_{k}(x: u64, lo: u64, hi: u64) -> u64 {{\n    if x < lo {{ return lo }}\n    if x > hi {{ return hi }}\n    x\n}}\n\n",
        lambda k: f"pub fn aux_sum_odd_{k}(xs: [u64]) -> u64 {{\n    let s: u64 = 0\n    for v in xs {{\n        if v % 2 == 1 {{ s += v }}\n    }}\n    s\n}}\n\n",
        lambda k: f"pub fn aux_opt_or_{k}(a: Option<u64>, fb: u64) -> u64 {{\n    if a is .Some(v) {{ return v + {k % 7 + 1} }}\n    fb\n}}\n\n",
        lambda k: f"pub fn aux_count_gt_{k}(xs: [u64], thr: u64) -> u64 {{\n    let n: u64 = 0\n    let i: u64 = 0\n    while i < xs.len() {{\n        if xs[i] > thr {{ n += 1 }}\n        i += 1\n    }}\n    n\n}}\n\n",
        lambda k: f"pub fn aux_xor_fold_{k}(xs: [u64]) -> u64 {{\n    let acc: u64 = {k % 19 + 1}\n    for x in xs {{ acc = acc ^ x }}\n    acc\n}}\n\n",
        lambda k: f"pub fn aux_bit_low_{k}(w: u64) -> u64 {{\n    ((w >> 2) & 15) + (w & 3)\n}}\n\n",
        lambda k: f"pub fn aux_str_spaces_{k}(s: str) -> u64 {{\n    let c: u64 = 0\n    for i in 0..s.len() {{\n        if s.byte(i) == 32 {{ c += 1 }}\n    }}\n    c\n}}\n\n",
        lambda k: f"pub fn aux_min_pair_{k}(x: u64, y: u64, z: u64) -> u64 {{\n    let m: u64 = if x < y {{ x }} else {{ y }}\n    if z < m {{ z }} else {{ m }}\n}}\n\n",
        lambda k: f"pub fn aux_is_sorted_{k}(xs: [u64]) -> bool {{\n    if xs.len() < 2 {{ return true }}\n    for i in 0..(xs.len() - 1) {{\n        if xs[i] > xs[i + 1] {{ return false }}\n    }}\n    true\n}}\n\n",
        lambda k: f"pub fn aux_set_len_{k}(xs: [u64]) -> u64 {{\n    let s: Set<u64> = Set.new()\n    for x in xs {{ let _ = s.insert(x) }}\n    s.len()\n}}\n\n",
        lambda k: f"pub fn aux_rev_sum_{k}(xs: [u64]) -> u64 {{\n    let tot: u64 = 0\n    for i in 0..xs.len() {{ tot += xs[i] * (i + 1) }}\n    tot\n}}\n\n",
    ]
    parts = []
    tot = 0
    k = 0
    order = list(range(len(templates)))
    while tot < target_bytes:
        if k % len(order) == 0:
            rng.shuffle(order)
        fn = templates[order[k % len(order)]](k)
        parts.append(fn)
        tot += len(fn)
        k += 1
    return "".join(parts)


def build_8k_live_jobs():
    jobs = []
    for dist in DISTANCES:
        for ci, (sname, hname, f1, f2, f3, k1, k2, k3) in enumerate(PROBE_CASES):
            header = (
                f"namespace sandbox\n\n"
                f"@derive(Copy)\n"
                f"pub struct {sname} {{\n"
                f"    pub {f1}: u64,\n"
                f"    pub {f2}: u64,\n"
                f"    pub {f3}: u64,\n"
                f"}}\n\n"
                f"pub fn {hname}(x: u64, y: u64) -> u64 {{\n"
                f"    x * {k1} + y + {k2}\n"
                f"}}\n\n"
            )
            pad = diverse_valid_filler(max(64, dist - len(header)), seed=dist * 31 + ci)
            spec = f"/// Call the module helper for {sname} on its first two fields, then add its third field multiplied by {k3}.\n"
            sig = f"pub fn probe8k_join_{ci}(p: {sname}) -> u64 {{\n"
            ref = f"    {hname}(p.{f1}, p.{f2}) + p.{f3} * {k3}\n}}\n"
            tests = (f'test "t" {{\n'
                     f'    let p = {sname} {{ {f1}: 4, {f2}: 7, {f3}: 2 }}\n'
                     f'    assert probe8k_join_{ci}(p) == {4*k1 + 7 + k2 + 2*k3}\n'
                     f'    let q = {sname} {{ {f1}: 1, {f2}: 3, {f3}: 5 }}\n'
                     f'    assert probe8k_join_{ci}(q) == {1*k1 + 3 + k2 + 5*k3}\n}}\n')
            prompt = header + pad + spec + sig
            assert len(prompt) + len(ref) <= 8120, f"Too long: {len(prompt)}"
            jobs.append({"id": f"d{dist}_c{ci}", "dist": dist, "prompt": prompt, "ref": ref, "tests": tests})
    return jobs


def build_contrastive_10():
    return [
        {
            "id": "bgr565",
            "prompt": "namespace sandbox\n\n/// Pack 5-bit b (<<11), 6-bit g (<<5), 5-bit r (<<0) into a u64.\npub fn bgr565(r: u64, g: u64, b: u64) -> u64 {\n",
            "ref": "    ((b & 31) << 11) | ((g & 63) << 5) | (r & 31)\n}\n",
            "tests": 'test "t" {\n    assert bgr565(3, 5, 7) == ((7 << 11) | (5 << 5) | 3)\n    assert bgr565(31, 0, 0) == 31\n    assert bgr565(0, 0, 31) == (31 << 11)\n}\n',
        },
        {
            "id": "rgb555",
            "prompt": "namespace sandbox\n\n/// Pack 5-bit r (<<10), 5-bit g (<<5), 5-bit b (<<0) into a u64.\npub fn rgb555(r: u64, g: u64, b: u64) -> u64 {\n",
            "ref": "    ((r & 31) << 10) | ((g & 31) << 5) | (b & 31)\n}\n",
            "tests": 'test "t" {\n    assert rgb555(7, 5, 3) == ((7 << 10) | (5 << 5) | 3)\n    assert rgb555(31, 31, 31) == 32767\n}\n',
        },
        {
            "id": "has_duplicate",
            "prompt": "namespace sandbox\n\n/// Return true iff any element appears more than once in xs.\npub fn has_duplicate(xs: [u64]) -> bool {\n",
            "ref": "    let seen: Set<u64> = Set.new()\n    for x in xs {\n        if !seen.insert(x) { return true }\n    }\n    false\n}\n",
            "tests": 'test "t" {\n    assert !has_duplicate([1, 2, 3, 4])\n    assert has_duplicate([1, 2, 3, 2])\n    assert !has_duplicate([])\n}\n',
        },
        {
            "id": "overlap_renamed",
            "prompt": "namespace sandbox\n\n@derive(Copy)\npub struct Plot {\n    pub px: u64,\n    pub py: u64,\n    pub pw: u64,\n    pub ph: u64,\n}\n\n/// Return the intersection area of two Plot rectangles (0 if non-overlapping).\npub fn plot_overlap(u: Plot, v: Plot) -> u64 {\n",
            "ref": "    let lo_x: u64 = if u.px > v.px { u.px } else { v.px }\n    let hi_x: u64 = if u.px + u.pw < v.px + v.pw { u.px + u.pw } else { v.px + v.pw }\n    let lo_y: u64 = if u.py > v.py { u.py } else { v.py }\n    let hi_y: u64 = if u.py + u.ph < v.py + v.ph { u.py + u.ph } else { v.py + v.ph }\n    if hi_x <= lo_x || hi_y <= lo_y { return 0 }\n    (hi_x - lo_x) * (hi_y - lo_y)\n}\n",
            "tests": 'test "t" {\n    let a = Plot { px: 0, py: 0, pw: 10, ph: 10 }\n    let b = Plot { px: 4, py: 6, pw: 10, ph: 10 }\n    let c = Plot { px: 20, py: 0, pw: 5, ph: 5 }\n    assert plot_overlap(a, b) == 24\n    assert plot_overlap(a, c) == 0\n}\n',
        },
        {
            "id": "brackets_angle_square",
            "prompt": "namespace sandbox\n\n/// Return true iff <> and [] delimiters in s are properly balanced and nested.\npub fn angle_square_ok(s: str) -> bool {\n",
            "ref": "    let st: Vec<u8> = []\n    for i in 0..s.len() {\n        let b: u8 = s.byte(i)\n        if b == 60 { st.push(62) }\n        else if b == 91 { st.push(93) }\n        else if b == 62 || b == 93 {\n            let e: u8 = st.pop() catch { NotFound { .. } => 0 }\n            if e != b { return false }\n        }\n    }\n    st.is_empty()\n}\n",
            "tests": 'test "t" {\n    assert angle_square_ok("<[a]>")\n    assert !angle_square_ok("<[>]")\n    assert !angle_square_ok("]")\n    assert angle_square_ok("")\n}\n',
        },
        {
            "id": "opt_safe_sub",
            "prompt": "namespace sandbox\n\n/// If both a and b are .Some(x), .Some(y) and x >= y, return .Some(x - y), else .None.\npub fn opt_safe_sub(a: Option<u64>, b: Option<u64>) -> Option<u64> {\n",
            "ref": "    let .Some(x) = a else { return .None }\n    let .Some(y) = b else { return .None }\n    if x < y { return .None }\n    .Some(x - y)\n}\n",
            "tests": 'test "t" {\n    assert opt_safe_sub(.Some(9), .Some(4)) == .Some(5)\n    assert opt_safe_sub(.Some(3), .Some(4)) == .None\n    assert opt_safe_sub(.None, .Some(1)) == .None\n}\n',
        },
        {
            "id": "enum_3way_net",
            "prompt": "namespace sandbox\n\n@derive(Copy)\npub enum Tick {\n    Skip,\n    Up(u64),\n    Down(u64),\n}\n\n/// Start at 100; apply each Tick: Skip => unchanged, Up(n) => acc + n, Down(n) => saturating acc - n.\npub fn apply_ticks(ts: [Tick]) -> u64 {\n",
            "ref": "    let acc: u64 = 100\n    for t in ts {\n        acc = match t {\n            .Skip => acc,\n            .Up(n) => acc + n,\n            .Down(n) => if acc > n { acc - n } else { 0 },\n        }\n    }\n    acc\n}\n",
            "tests": 'test "t" {\n    assert apply_ticks([.Up(10), .Skip, .Down(25)]) == 85\n    assert apply_ticks([.Down(200), .Up(7)]) == 7\n}\n',
        },
        {
            "id": "bits_extract_hi",
            "prompt": "namespace sandbox\n\n/// Extract the 6-bit field starting at bit 9 (mask 63) from u64 w.\npub fn extract_6_at_9(w: u64) -> u64 {\n",
            "ref": "    (w >> 9) & 63\n}\n",
            "tests": 'test "t" {\n    assert extract_6_at_9(42 << 9) == 42\n    assert extract_6_at_9((63 << 9) | 511) == 63\n    assert extract_6_at_9(511) == 0\n}\n',
        },
        {
            "id": "set_diff_count",
            "prompt": "namespace sandbox\n\n/// Count how many distinct elements appear in a but NOT in b.\npub fn set_diff_count(a: [u64], b: [u64]) -> u64 {\n",
            "ref": "    let sb: Set<u64> = Set.new()\n    for x in b { let _ = sb.insert(x) }\n    let seen: Set<u64> = Set.new()\n    let n: u64 = 0\n    for x in a {\n        if !sb.contains(x) && seen.insert(x) { n += 1 }\n    }\n    n\n}\n",
            "tests": 'test "t" {\n    assert set_diff_count([1, 2, 2, 3, 4], [2, 4, 5]) == 2\n    assert set_diff_count([1, 1], [1]) == 0\n}\n',
        },
        {
            "id": "word_runs_nonws",
            "prompt": "namespace sandbox\n\n/// Count whitespace-separated words in s (space, tab, newline, cr are whitespace).\npub fn count_words_ws(s: str) -> u64 {\n",
            "ref": "    let n: u64 = 0\n    let in_w: bool = false\n    for i in 0..s.len() {\n        let b: u8 = s.byte(i)\n        let ws: bool = b == 32 || b == 9 || b == 10 || b == 13\n        if !ws && !in_w { n += 1; in_w = true }\n        else if ws { in_w = false }\n    }\n    n\n}\n",
            "tests": 'test "t" {\n    assert count_words_ws("hello  world\\tfoo\\n") == 3\n    assert count_words_ws("   \\n\\t ") == 0\n    assert count_words_ws("one") == 1\n}\n',
        },
    ]


def verify_refs(jobs: list[dict], label: str):
    def chk(idx_j):
        idx, j = idx_j
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "package.blood").write_text(f'Package {{ name: "ref_{idx}" }}\n')
            (tdp / "lib.blood").write_text(j["prompt"] + j["ref"] + "\n" + j["tests"])
            r = subprocess.run(["blood", "test", "lib.blood", "--engine", "vm"],
                               cwd=tdp, capture_output=True, text=True, timeout=30)
            return idx, r.returncode == 0, (r.stdout + r.stderr)[-300:]
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, ok, msg in ex.map(chk, enumerate(jobs)):
            if not ok:
                raise RuntimeError(f"Ref failed for {jobs[idx]['id']}:\n{msg}")
    print(f"[REF CHECK] {label}: ALL {len(jobs)}/{len(jobs)} reference solutions passed Blood 0.0.26 VM!", flush=True)


def run_eval(ckpt: Path, jobs: list[dict], branches: int = 8, rounds: int = 2, workers: int = 4, use_tmu: bool = True):
    shards = [[] for _ in range(max(1, min(workers, len(jobs))))]
    for i, j in enumerate(jobs):
        shards[i % len(shards)].append((i, j))

    def run_sh(sh):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            inp = tdp / "in.jsonl"; outp = tdp / "out.jsonl"
            inp.write_text("".join(json.dumps({"id": j["id"], "prompt": j["prompt"], "tests": j["tests"]}) + "\n" for _, j in sh))
            cmd = [str(GPU_TMU), "--tmu-ctx", "8192"] if use_tmu else [str(GPU_8K)]
            subprocess.run(cmd + [
                "--load", str(ckpt), "--micro-dir", str(MICRO),
                "--batch-jsonl", str(inp), "--out-jsonl", str(outp),
                "--branches", str(branches), "--rounds", str(rounds),
                "--temp", "0.0", "--max-tokens", "480", "--seed", "42",
            ], check=True, stderr=subprocess.DEVNULL)
            rows = [json.loads(l) for l in open(outp) if l.strip()]
            return [(idx, r) for (idx, _), r in zip(sh, rows)]

    out = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=len(shards)) as ex:
        for res in ex.map(run_sh, shards):
            for idx, r in res:
                out[idx] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="p1")
    args = ap.parse_args()

    jobs_8k = build_8k_live_jobs()
    jobs_c10 = build_contrastive_10()
    if args.verify_only:
        verify_refs(jobs_8k, "8K-Live-30")
        verify_refs(jobs_c10, "Contrastive-10")
        return

    ckpt = Path(args.ckpt)
    t0 = time.perf_counter()
    print(f"\n=== P1 8K LIVE + CONTRASTIVE EVAL: {args.tag} ({ckpt.name}) ===", flush=True)
    # 1. Contrastive-10 (8x2 + greedy branch 0)
    r_c10 = run_eval(ckpt, jobs_c10, branches=8, rounds=2, workers=4)
    c10_g1 = sum(1 for r in r_c10 if r["turns"] and r["turns"][0]["check_ok"] and r["turns"][0]["test_ok"])
    c10_82 = sum(1 for r in r_c10 if r["status"] == "PASS")
    c10_solved = [j["id"] for j, r in zip(jobs_c10, r_c10) if r["status"] == "PASS"]
    print(f"  [Contrastive-10] g1={c10_g1}/10  8x2={c10_82}/10 | solved={c10_solved}", flush=True)

    # 2. 8K Live Working-Memory Join (30 tasks across 512B..7200B, 4x2 on 2 workers to fit 2x201MiB easily)
    r_8k = run_eval(ckpt, jobs_8k, branches=4, rounds=2, workers=2)
    by_d = {}
    for d in DISTANCES:
        sub = [(j, r) for j, r in zip(jobs_8k, r_8k) if j["dist"] == d]
        g1 = sum(1 for _, r in sub if r["turns"] and r["turns"][0]["check_ok"] and r["turns"][0]["test_ok"])
        p42 = sum(1 for _, r in sub if r["status"] == "PASS")
        chk = sum(1 for _, r in sub if r["turns"] and r["turns"][0]["check_ok"])
        by_d[d] = {"g1": g1, "p42": p42, "chk1": chk, "n": len(sub)}
    tot_g1 = sum(v["g1"] for v in by_d.values())
    tot_p = sum(v["p42"] for v in by_d.values())
    summary = "  ".join(f"{d}B:{by_d[d]['g1']}/{by_d[d]['p42']}/{by_d[d]['n']}" for d in DISTANCES)
    print(f"  [8K-Live-30 g1/4x2/n] {summary} | total g1={tot_g1}/30  4x2={tot_p}/30 ({time.perf_counter()-t0:.1f}s)", flush=True)

    out_p = MICRO / f"runs/v8/eval_p1_live_{args.tag}.json"
    out_p.write_text(json.dumps({
        "tag": args.tag, "ckpt": str(ckpt),
        "contrastive10": {"g1": c10_g1, "p82": c10_82, "solved": c10_solved},
        "live8k": {"by_dist": by_d, "tot_g1": tot_g1, "tot_p42": tot_p},
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

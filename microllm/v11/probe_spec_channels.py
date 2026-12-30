#!/usr/bin/env python3
"""
5-Channel Causal Spec-Grounding Probe (Base-10k vs Coder-v3):
Measures exact ground-truth body BPB across 5 controlled prompt channels:
  C0_anon_bare    : neutral fn name `f(...)`, NO docstring
  C1_anon_wrong   : neutral fn name `f(...)`, WRONG adversarial docstring
  C2_anon_english : neutral fn name `f(...)`, TRUE English docstring
  C3_anon_formula : neutral fn name `f(...)`, TRUE explicit symbolic formula in `///`
  C4_named_bare   : TRUE descriptive fn name (`lerp_f32`, `cayley_cos`, ...), NO docstring
  C5_named_formula: TRUE descriptive fn name + TRUE symbolic formula in `///`
  C6_sibling      : TRUE sibling helper above + TRUE name + formula (where applicable)
Directly quantifies how many bits/byte the model extracts from:
  - Docstring English (`C0 - C2`), Docstring Formula (`C0 - C3`), Adversarial sensitivity (`C1 - C2`),
  - Function Name (`C0 - C4`), and Sibling Code (`C5 - C6`)!
"""
import os, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
GEN_CPU = os.path.join(MICRO, "v11/gen_cpu")
CKPTS = [
    ("Base-10k", os.path.join(MICRO, "ckpts/blood_v7_6l_10k.bin")),
    ("Coder-v2", os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v2.bin")),
    ("Coder-v3", os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin")),
]

WRONG_DOC = "/// Parses a hex digit from an ASCII byte or returns 255 on invalid input.\n"

CASES = [
    # In-distribution primitives
    dict(
        group="ID", name="max_u64",
        sig_named="pub fn max_u64(a: u64, b: u64) -> u64 {\n",
        sig_anon="pub fn f(a: u64, b: u64) -> u64 {\n",
        eng="/// Returns the larger of two unsigned integers a and b.\n",
        form="/// Returns if a > b { a } else { b }.\n",
        body="    if a > b { a } else { b }\n}\n",
    ),
    dict(
        group="ID", name="dot_f32",
        sig_named="pub fn dot_f32(a: [f32], b: [f32]) -> f32 {\n",
        sig_anon="pub fn f(a: [f32], b: [f32]) -> f32 {\n",
        eng="/// Returns the dot product of two f32 slices a and b.\n",
        form="/// Computes sum += a[i] * b[i] for i in 0u64..a.len().\n",
        body="    let sum: f32 = 0.0f32\n    for i in 0u64..a.len() {\n        sum += a[i] * b[i]\n    }\n    sum\n}\n",
    ),
    dict(
        group="ID", name="clamp_u64",
        sig_named="pub fn clamp_u64(x: u64, lo: u64, hi: u64) -> u64 {\n",
        sig_anon="pub fn f(x: u64, lo: u64, hi: u64) -> u64 {\n",
        eng="/// Clamps x to the inclusive range [lo, hi].\n",
        form="/// Returns lo if x < lo, hi if x > hi, else x.\n",
        body="    if x < lo {\n        lo\n    } else if x > hi {\n        hi\n    } else {\n        x\n    }\n}\n",
    ),
    # Novel OOD Spinor & math kernels
    dict(
        group="OOD", name="lerp_f32",
        sig_named="pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {\n",
        sig_anon="pub fn f(a: f32, b: f32, t: f32) -> f32 {\n",
        eng="/// Linearly interpolates between a and b by fraction t.\n",
        form="/// Returns (1.0f32 - t) * a + t * b.\n",
        body="    (1.0f32 - t) * a + t * b\n}\n",
    ),
    dict(
        group="OOD", name="cayley_cos",
        sig_named="pub fn cayley_cos(t: f32) -> f32 {\n",
        sig_anon="pub fn f(t: f32) -> f32 {\n",
        eng="/// Returns the rational Cayley cosine for tangent parameter t.\n",
        form="/// Computes let t2 = t * t; (1.0f32 - t2) / (1.0f32 + t2).\n",
        body="    let t2 = t * t\n    (1.0f32 - t2) / (1.0f32 + t2)\n}\n",
    ),
    dict(
        group="OOD", name="cayley_sinh",
        sig_named="pub fn cayley_sinh(t: f32) -> f32 {\n",
        sig_anon="pub fn f(t: f32) -> f32 {\n",
        eng="/// Returns the rational hyperbolic Cayley sine for rapidity parameter t.\n",
        form="/// Computes let t2 = t * t; (2.0f32 * t) / (1.0f32 - t2).\n",
        sibling="pub fn cayley_cosh(t: f32) -> f32 {\n    let t2 = t * t\n    (1.0f32 + t2) / (1.0f32 - t2)\n}\n\n",
        body="    let t2 = t * t\n    (2.0f32 * t) / (1.0f32 - t2)\n}\n",
    ),
    dict(
        group="OOD", name="spinor_energy",
        sig_named="pub fn spinor_energy(xs: [f32]) -> f32 {\n",
        sig_anon="pub fn f(xs: [f32]) -> f32 {\n",
        eng="/// Returns the sum of squares of all elements in slice xs.\n",
        form="/// Computes sum += xs[i] * xs[i] for i in 0u64..xs.len().\n",
        sibling="pub fn dot_f32(a: [f32], b: [f32]) -> f32 {\n    let sum: f32 = 0.0f32\n    for i in 0u64..a.len() {\n        sum += a[i] * b[i]\n    }\n    sum\n}\n\n",
        body="    let sum: f32 = 0.0f32\n    for i in 0u64..xs.len() {\n        sum += xs[i] * xs[i]\n    }\n    sum\n}\n",
    ),
    dict(
        group="OOD", name="split_norm_sq",
        sig_named="pub fn split_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n",
        sig_anon="pub fn f(a: f32, b: f32, c: f32, d: f32) -> f32 {\n",
        eng="/// Returns the indefinite split-quaternion squared norm.\n",
        form="/// Returns a * a + b * b - c * c - d * d.\n",
        sibling="pub fn euclid_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n    a * a + b * b + c * c + d * d\n}\n\n",
        body="    a * a + b * b - c * c - d * d\n}\n",
    ),
    dict(
        group="OOD", name="rule30_step",
        sig_named="pub fn rule30_step(cells: u64) -> u64 {\n",
        sig_anon="pub fn f(cells: u64) -> u64 {\n",
        eng="/// One step of Rule 30 cellular automaton on a 64-bit ring.\n",
        form="/// Computes left = (cells << 1u64) | (cells >> 63u64); right = (cells >> 1u64) | (cells << 63u64); left ^ (cells | right).\n",
        body="    let left = (cells << 1u64) | (cells >> 63u64)\n    let right = (cells >> 1u64) | (cells << 63u64)\n    left ^ (cells | right)\n}\n",
    ),
]


def score_one(job):
    ckpt_path, prompt, body = job
    with tempfile.TemporaryDirectory(prefix="sc_ch_") as td:
        pf = os.path.join(td, "p.txt")
        bf = os.path.join(td, "b.txt")
        open(pf, "w").write(prompt)
        open(bf, "w").write(body)
        r = subprocess.run(
            [GEN_CPU, "--load", ckpt_path, "--prompt-file", pf, "--score-body", bf],
            capture_output=True, text=True, check=True,
        )
        bpb, n = r.stdout.strip().split()
        return float(bpb), int(n)


def main():
    hdr = "namespace sandbox\n\n"
    jobs = []
    meta = []
    for cname, cpath in CKPTS:
        for case in CASES:
            variants = [
                ("C0_anon_bare", hdr + case["sig_anon"]),
                ("C1_anon_wrong", hdr + WRONG_DOC + case["sig_anon"]),
                ("C2_anon_eng", hdr + case["eng"] + case["sig_anon"]),
                ("C3_anon_form", hdr + case["form"] + case["sig_anon"]),
                ("C4_named_bare", hdr + case["sig_named"]),
                ("C5_named_form", hdr + case["form"] + case["sig_named"]),
            ]
            if "sibling" in case:
                variants.append(("C6_sibling_form", hdr + case["sibling"] + case["form"] + case["sig_named"]))
            for vname, pr in variants:
                jobs.append((cpath, pr, case["body"]))
                meta.append((cname, case["group"], case["name"], vname))

    with ThreadPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(score_one, jobs))

    table = {}
    for (cname, grp, fn, vname), (bpb, n) in zip(meta, res):
        table[(cname, fn, vname)] = bpb

    for cname, _ in CKPTS:
        print(f"\n{'='*104}\nMODEL: {cname}  (Ground-truth body BPB; lower = better; Δ = bits/byte GAIN from channel)\n{'='*104}")
        print(f"{'Fn':16s} {'Grp':3s} | {'C0_bare':7s} {'C1_wrng':7s} {'C2_eng':7s} {'C3_form':7s} {'C4_name':7s} {'C5_n+fm':7s} {'C6_sibl':7s} | {'ΔEng':>6s} {'ΔForm':>6s} {'ΔName':>6s} {'ΔSibl':>6s}")
        print("-" * 104)
        for grp in ("ID", "OOD"):
            sums = {k: [] for k in ("d_eng", "d_form", "d_adv", "d_name", "d_sibl", "c0", "c3", "c4", "c5")}
            for case in [c for c in CASES if c["group"] == grp]:
                fn = case["name"]
                c0 = table[(cname, fn, "C0_anon_bare")]
                c1 = table[(cname, fn, "C1_anon_wrong")]
                c2 = table[(cname, fn, "C2_anon_eng")]
                c3 = table[(cname, fn, "C3_anon_form")]
                c4 = table[(cname, fn, "C4_named_bare")]
                c5 = table[(cname, fn, "C5_named_form")]
                c6 = table.get((cname, fn, "C6_sibling_form"))
                d_eng = c0 - c2
                d_form = c0 - c3
                d_adv = c1 - c2
                d_name = c0 - c4
                d_sibl = (c5 - c6) if c6 is not None else None
                sums["d_eng"].append(d_eng); sums["d_form"].append(d_form)
                sums["d_adv"].append(d_adv); sums["d_name"].append(d_name)
                sums["c0"].append(c0); sums["c3"].append(c3); sums["c4"].append(c4); sums["c5"].append(c5)
                if d_sibl is not None: sums["d_sibl"].append(d_sibl)
                s6 = f"{c6:7.3f}" if c6 is not None else "    -  "
                ds = f"{d_sibl:+6.3f}" if d_sibl is not None else "    - "
                print(f"{fn:16s} {grp:3s} | {c0:7.3f} {c1:7.3f} {c2:7.3f} {c3:7.3f} {c4:7.3f} {c5:7.3f} {s6} | {d_eng:+6.3f} {d_form:+6.3f} {d_name:+6.3f} {ds}")
            avg = lambda xs: sum(xs)/len(xs) if xs else 0.0
            print(f"{'MEAN '+grp:16s}     | {avg(sums['c0']):7.3f}         {avg(sums['c0'])-avg(sums['d_eng']):7.3f} {avg(sums['c3']):7.3f} {avg(sums['c4']):7.3f} {avg(sums['c5']):7.3f}         | {avg(sums['d_eng']):+6.3f} {avg(sums['d_form']):+6.3f} {avg(sums['d_name']):+6.3f} {avg(sums['d_sibl']):+6.3f}  (adv C1-C2={avg(sums['d_adv']):+.3f})")


if __name__ == "__main__":
    main()

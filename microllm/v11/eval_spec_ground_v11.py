#!/usr/bin/env python3
"""
Head-to-head evaluation of Contrastive Spec-Grounding CPU SFT (`ckpts/blood_v7_6l_spec_ground_v11.bin`)
vs `Coder-v3` (`ckpts/blood_v7_6l_coder_v3_gpu_iid.bin`) on:
  1. 5-Channel Causal Spec-Grounding Probe (ID + OOD ΔEng, ΔForm, ΔName, ΔSibl)
  2. 6-Function Novel Hyperbolic Cayley SO+(1,1) / Spin(2,1) Blood Spinor Kernel
     (BOTH prose-English specs AND Blood-syntax algebraic specs, bare + scope_mem)
  3. Full End-to-End Composed Model-Written Blood Kernel Physics Test (`blood test`)!
"""
import os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_spec_channels as psc
import play_round4 as r4

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
BLOOD = "/home/joseph/.local/bin/blood"
PKG_BLOOD = os.path.join(MICRO, "blood_eval/sandbox/package.blood")
SCOPE_BIN = os.path.join(MICRO, "v11/code_v11_scope_mem")

CKPTS_CMP = [
    ("Coder-v3", os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin")),
    ("SpecGnd-CPU-737K", os.path.join(MICRO, "ckpts/blood_v7_6l_spec_ground_v11.bin")),
    ("SpecGnd-GPU-41M", os.path.join(MICRO, "ckpts/blood_v7_6l_spec_ground_gpu.bin")),
]


def run_5ch():
    hdr = "namespace sandbox\n\n"
    jobs, meta = [], []
    for cname, cpath in CKPTS_CMP:
        for case in psc.CASES:
            variants = [
                ("C0_anon_bare", hdr + case["sig_anon"]),
                ("C1_anon_wrong", hdr + psc.WRONG_DOC + case["sig_anon"]),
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
        res = list(ex.map(psc.score_one, jobs))
    table = {(c, fn, vn): bpb for (c, g, fn, vn), (bpb, _) in zip(meta, res)}

    for cname, _ in CKPTS_CMP:
        print(f"\n{'='*100}\n5-CHANNEL PROBE: {cname}\n{'='*100}")
        print(f"{'Fn':16s} {'Grp':3s} | {'C0_bare':7s} {'C2_eng':7s} {'C3_form':7s} {'C5_n+fm':7s} {'C6_sibl':7s} | {'ΔEng':>6s} {'ΔForm':>6s} {'ΔSibl':>6s} {'Adv':>6s}")
        for grp in ("ID", "OOD"):
            de, df, ds, da, c3s, c5s = [], [], [], [], [], []
            for case in [c for c in psc.CASES if c["group"] == grp]:
                fn = case["name"]
                c0 = table[(cname, fn, "C0_anon_bare")]
                c1 = table[(cname, fn, "C1_anon_wrong")]
                c2 = table[(cname, fn, "C2_anon_eng")]
                c3 = table[(cname, fn, "C3_anon_form")]
                c5 = table[(cname, fn, "C5_named_form")]
                c6 = table.get((cname, fn, "C6_sibling_form"))
                de.append(c0 - c2); df.append(c0 - c3); da.append(c1 - c2)
                c3s.append(c3); c5s.append(c5)
                if c6 is not None: ds.append(c5 - c6)
                s6 = f"{c6:7.3f}" if c6 is not None else "    -  "
                ds_s = f"{c5 - c6:+6.3f}" if c6 is not None else "    - "
                print(f"{fn:16s} {grp:3s} | {c0:7.3f} {c2:7.3f} {c3:7.3f} {c5:7.3f} {s6} | {c0-c2:+6.3f} {c0-c3:+6.3f} {ds_s} {c1-c2:+6.3f}")
            avg = lambda x: sum(x)/len(x) if x else 0.0
            print(f"{'MEAN '+grp:16s}     |         {'':7s} {avg(c3s):7.3f} {avg(c5s):7.3f}         | {avg(de):+6.3f} {avg(df):+6.3f} {avg(ds):+6.3f} {avg(da):+6.3f}")


def run_novel_kernels():
    prompts = [t["prompt"] for t in r4.TASKS]
    draws = 16
    best_sg = {}

    for cname, cpath in CKPTS_CMP:
        for mname, mm in [("bare", 0), ("scope_mem", 3)]:
            with tempfile.TemporaryDirectory(prefix="sg_k_") as td:
                pbin, obin = td + "/p.bin", td + "/o.bin"
                open(pbin, "wb").write(b"\x00".join(p.encode() for p in prompts) + b"\x00")
                subprocess.run(
                    [SCOPE_BIN, cpath, pbin, obin, "--mem-mode", str(mm),
                     "--penalty", "1.00", "--draws", str(draws), "--seed", "101", "--threads", "12"],
                    cwd=MICRO, check=True, capture_output=True,
                )
                frames = [x.decode("utf-8", "replace") for x in open(obin, "rb").read().split(b"\x00")[:-1]]
            jobs = [(t["prompt"] + frames[ti * draws + d], t["test"])
                    for ti, t in enumerate(r4.TASKS) for d in range(draws)]
            with ThreadPoolExecutor(max_workers=12) as ex:
                verdicts = list(ex.map(r4.grade_one, jobs))

            tc = tp = tg = 0
            print(f"\n{'='*90}\nNOVEL HYPERBOLIC SPINOR KERNEL: {cname} + {mname}\n{'='*90}")
            for ti, t in enumerate(r4.TASKS):
                sub = verdicts[ti * draws : (ti + 1) * draws]
                nc = sum(1 for v, _ in sub if v in ("PASS", "test_fail", "timeout"))
                np = sum(1 for v, _ in sub if v == "PASS")
                gv = sub[0][0]
                tc += nc; tp += np; tg += (gv == "PASS")
                if np > 0:
                    pi = next(d for d, (v, _) in enumerate(sub) if v == "PASS")
                    pgen = frames[ti * draws + pi]
                    print(f"  [{t['name']:18s}] cmp={nc:2d}/16  PASS={np:2d}/16  greedy={gv:10s} | PASS(d{pi}): {pgen.strip().replace(chr(10),' ; ')[:75]}")
                    if cname == "SpecGnd-GPU-41M":
                        if t["name"] not in best_sg or (pi == 0 and best_sg[t["name"]][1] > 0):
                            best_sg[t["name"]] = (f"{cname}+{mname}", pi, t["sig"] + pgen)
                else:
                    print(f"  [{t['name']:18s}] cmp={nc:2d}/16  PASS= 0/16  greedy={gv:10s} | g: {frames[ti*draws].strip().replace(chr(10),' ; ')[:68]}")
            print(f"  >>> {cname}+{mname} TOTAL: compile={tc}/96  PASS={tp}/96  greedy_pass={tg}/6  tasks_solved={sum(1 for ti in range(len(r4.TASKS)) if any(v=='PASS' for v,_ in verdicts[ti*draws:(ti+1)*draws]))}/6")

    if best_sg:
        print(f"\n{'='*90}\nSPECGROUND-V11 MODEL-AUTHORED NOVEL SPINOR FUNCTIONS ({len(best_sg)}/{len(r4.TASKS)})\n{'='*90}")
        for t in r4.TASKS:
            if t["name"] in best_sg:
                tag, d, src = best_sg[t["name"]]
                print(f"// {tag} d{d}\n{src.strip()}\n")

    if len(best_sg) == len(r4.TASKS):
        out_dir = os.path.join(MICRO, "v11/novel_spinor_blood")
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy(PKG_BLOOD, os.path.join(out_dir, "package.blood"))
        parts = ["namespace sandbox\n"]
        for t in r4.TASKS:
            tag, d, src = best_sg[t["name"]]
            parts.append(f"// Model-authored by 41.2M Spinor-V7 ({tag}, draw d{d}):\n{src.strip()}\n")
        parts.append(
            'test "lorentz_cayley_invariants" {\n'
            '    let c = cayley_cosh(0.5f32)\n'
            '    let s = cayley_sinh(0.5f32)\n'
            '    let id = c * c - s * s\n'
            '    assert id > 0.999f32 && id < 1.001f32\n'
            '    let x0 = 3.0f32\n'
            '    let y0 = 1.0f32\n'
            '    let x1 = lorentz_boost_x(x0, y0, 0.4f32)\n'
            '    let y1 = lorentz_boost_x(y0, x0, 0.4f32)\n'
            '    let inv0 = x0 * x0 - y0 * y0\n'
            '    let inv1 = x1 * x1 - y1 * y1\n'
            '    assert (inv1 - inv0) > -0.002f32 && (inv1 - inv0) < 0.002f32\n'
            '    let x_kr = kr_blend(x1, 0.0f32, 0.25f32)\n'
            '    assert x_kr > 0.74f32 * x1 && x_kr < 0.76f32 * x1\n'
            '    let sn = split_norm_sq(x1, 0.0f32, y1, 0.0f32)\n'
            '    assert (sn - inv0) > -0.002f32 && (sn - inv0) < 0.002f32\n'
            '    let st: Vec<f32> = [x0, y0]\n'
            '    let en = spinor_energy(st.view_of())\n'
            '    assert en > 9.999f32 && en < 10.001f32\n'
            '}\n'
        )
        lib_path = os.path.join(out_dir, "lib.blood")
        open(lib_path, "w").write("\n".join(parts))
        r = subprocess.run([BLOOD, "test"], cwd=out_dir, capture_output=True, text=True, timeout=20)
        print(f">>> FULL END-TO-END MODEL-WRITTEN NOVEL SPINOR KERNEL TEST ({lib_path}): rc={r.returncode}")
        print(r.stdout.strip())


if __name__ == "__main__":
    run_5ch()
    run_novel_kernels()

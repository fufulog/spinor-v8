#!/usr/bin/env python3
"""
Round 3 Interactive Spinor-Kernel-in-Blood Lab (Zero-GPU CPU):
Tests the 3 cognitive hypotheses discovered in Rounds 1 & 2 on our 41.2M Coder-v3 model:
  H1 (Prior Hijacking): physics/single-letter names (`r`, `w`, `g`) vs clean math names (`a,b,t`, `xs`)
  H2 (Analogical Transfer vs Copy): sibling priming + bare vs live_mem (`--mem-mode 1`)
  H3 (Comment Deafness vs In-Code Thought Seed): `///` formula only vs 1-line in-code scaffold
  + Token-level microscope (`gen_cpu --trace-topk 5`) on the exact decision tokens!
Target novel kernel family: Hyperbolic Cayley SO+(1,1) Lorentz-Boost Spinor + Anchored Reset in Blood 0.0.25.
"""
import os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
CODE_BIN = os.path.join(MICRO, "runs/v8/build/code_v8_mem")
GEN_CPU = os.path.join(MICRO, "v11/gen_cpu")
BLOOD = "/home/joseph/.local/bin/blood"
CKPT = os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin")
PKG_BLOOD = os.path.join(MICRO, "blood_eval/sandbox/package.blood")


def run_batch(prompts, draws=16, mem_mode=0, penalty=1.00, seed=77):
    with tempfile.TemporaryDirectory(prefix="c8_r3_") as td:
        pbin = os.path.join(td, "prompts.bin")
        obin = os.path.join(td, "out.bin")
        open(pbin, "wb").write(b"\x00".join(p.encode("utf-8") for p in prompts) + b"\x00")
        cmd = [
            CODE_BIN, CKPT, pbin, obin,
            "--mem-mode", str(mem_mode), "--penalty", f"{penalty:.2f}",
            "--policy", "1", "--draws", str(draws), "--seed", str(seed), "--threads", "12",
        ]
        t0 = time.monotonic()
        res = subprocess.run(cmd, cwd=MICRO, capture_output=True, text=True, check=True)
        dt = time.monotonic() - t0
        raw = open(obin, "rb").read().split(b"\x00")
        assert raw[-1] == b""
        frames = [x.decode("utf-8", errors="replace") for x in raw[:-1]]
        assert len(frames) == len(prompts) * draws
        return frames, dt, res.stdout.strip()


def grade_one(args):
    full_code, test_block = args
    sb = tempfile.mkdtemp(prefix="bld_r3_", dir="/tmp")
    try:
        shutil.copy(PKG_BLOOD, os.path.join(sb, "package.blood"))
        src = full_code.rstrip() + "\n\n" + test_block.strip() + "\n"
        open(os.path.join(sb, "lib.blood"), "w").write(src)
        chk = subprocess.run([BLOOD, "check"], cwd=sb, capture_output=True, text=True, timeout=15)
        if chk.returncode != 0:
            err = (chk.stderr + "\n" + chk.stdout).strip()
            lines = [l.strip() for l in err.splitlines() if l.strip()]
            return "check_fail", " | ".join(lines[:2])[:140]
        tst = subprocess.run([BLOOD, "test"], cwd=sb, capture_output=True, text=True, timeout=15)
        if tst.returncode == 0 and "passed=1" in tst.stdout:
            return "PASS", "ok"
        err = (tst.stderr + "\n" + tst.stdout).strip()
        lines = [l.strip() for l in err.splitlines() if l.strip()]
        return "test_fail", " | ".join(lines[-2:])[:140]
    except subprocess.TimeoutExpired:
        return "timeout", "timeout"
    finally:
        shutil.rmtree(sb, ignore_errors=True)


TASKS = [
    # H1a: kr_blend vs lerp_f32 (same math: (1 - t) * a + t * b!)
    dict(
        name="1a_lerp_f32_clean",
        prompt=(
            "namespace sandbox\n\n"
            "/// Linearly interpolates between a and b by t.\n"
            "pub fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {\n"
        ),
        test=(
            'test "lerp_exact" {\n'
            '    let v0 = lerp_f32(2.0f32, 10.0f32, 0.0f32)\n'
            '    assert v0 > 1.999f32 && v0 < 2.001f32\n'
            '    let v1 = lerp_f32(2.0f32, 10.0f32, 0.25f32)\n'
            '    assert v1 > 3.999f32 && v1 < 4.001f32\n'
            '    let v2 = lerp_f32(2.0f32, 10.0f32, 1.0f32)\n'
            '    assert v2 > 9.999f32 && v2 < 10.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="1b_kr_blend_clean_vars",
        prompt=(
            "namespace sandbox\n\n"
            "/// Linearly interpolates between prev and anchor by alpha.\n"
            "pub fn kr_blend(prev: f32, anchor: f32, alpha: f32) -> f32 {\n"
        ),
        test=(
            'test "kr_exact" {\n'
            '    let v0 = kr_blend(2.0f32, 10.0f32, 0.0f32)\n'
            '    assert v0 > 1.999f32 && v0 < 2.001f32\n'
            '    let v1 = kr_blend(2.0f32, 10.0f32, 0.25f32)\n'
            '    assert v1 > 3.999f32 && v1 < 4.001f32\n'
            '}\n'
        ),
    ),
    # H1b + H2: spinor_energy with dot_f32 sibling vs blind clean name
    dict(
        name="2a_sum_sq_clean",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns the sum of squares of all elements in xs.\n"
            "pub fn sum_sq_f32(xs: [f32]) -> f32 {\n"
        ),
        test=(
            'test "sum_sq_exact" {\n'
            '    let a: Vec<f32> = [3.0f32, 4.0f32]\n'
            '    let e = sum_sq_f32(a.view_of())\n'
            '    assert e > 24.99f32 && e < 25.01f32\n'
            '    let b: Vec<f32> = [0.5f32, -0.5f32, 0.5f32, 0.5f32]\n'
            '    let e2 = sum_sq_f32(b.view_of())\n'
            '    assert e2 > 0.999f32 && e2 < 1.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="2b_spinor_energy_with_dot_sibling",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns the dot product of slices a and b.\n"
            "pub fn dot_f32(a: [f32], b: [f32]) -> f32 {\n"
            "    let sum: f32 = 0.0f32\n"
            "    for i in 0u64..a.len() {\n"
            "        sum += a[i] * b[i]\n"
            "    }\n"
            "    sum\n"
            "}\n\n"
            "/// Returns the squared L2 norm (sum of squares) of spinor slice xs.\n"
            "pub fn spinor_energy(xs: [f32]) -> f32 {\n"
        ),
        test=(
            'test "energy_exact" {\n'
            '    let a: Vec<f32> = [3.0f32, 4.0f32]\n'
            '    let e = spinor_energy(a.view_of())\n'
            '    assert e > 24.99f32 && e < 25.01f32\n'
            '    let b: Vec<f32> = [0.5f32, -0.5f32, 0.5f32, 0.5f32]\n'
            '    let e2 = spinor_energy(b.view_of())\n'
            '    assert e2 > 0.999f32 && e2 < 1.001f32\n'
            '}\n'
        ),
    ),
    # H2 + H3: Hyperbolic Cayley SO+(1,1) cosh/sinh (novel Lorentzian spinor variant!)
    dict(
        name="3a_cayley_cosh_seed",
        prompt=(
            "namespace sandbox\n\n"
            "/// Rational hyperbolic Cayley cosine (1 + t*t) / (1 - t*t) for rapidity parameter t.\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
        ),
        test=(
            'test "cosh_exact" {\n'
            '    let c0 = cayley_cosh(0.0f32)\n'
            '    assert c0 > 0.999f32 && c0 < 1.001f32\n'
            '    let ch = cayley_cosh(0.5f32)\n'
            '    assert ch > 1.665f32 && ch < 1.668f32\n'
            '}\n'
        ),
    ),
    dict(
        name="3b_cayley_sinh_after_cosh",
        prompt=(
            "namespace sandbox\n\n"
            "/// Rational hyperbolic Cayley cosine (1 + t*t) / (1 - t*t).\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (1.0f32 + t2) / (1.0f32 - t2)\n"
            "}\n\n"
            "/// Rational hyperbolic Cayley sine (2 * t) / (1 - t*t).\n"
            "pub fn cayley_sinh(t: f32) -> f32 {\n"
        ),
        test=(
            'test "sinh_exact" {\n'
            '    let s0 = cayley_sinh(0.0f32)\n'
            '    assert s0 > -0.001f32 && s0 < 0.001f32\n'
            '    let sh = cayley_sinh(0.5f32)\n'
            '    assert sh > 1.332f32 && sh < 1.335f32\n'
            '}\n'
        ),
    ),
    dict(
        name="4a_lorentz_boost_x_bare_sig",
        prompt=(
            "namespace sandbox\n\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (1.0f32 + t2) / (1.0f32 - t2)\n"
            "}\n\n"
            "pub fn cayley_sinh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (2.0f32 * t) / (1.0f32 - t2)\n"
            "}\n\n"
            "/// Applies SO+(1,1) Lorentz boost to x component: cosh * x + sinh * y.\n"
            "pub fn lorentz_boost_x(x: f32, y: f32, t: f32) -> f32 {\n"
        ),
        test=(
            'test "boost_x_exact" {\n'
            '    let b0 = lorentz_boost_x(1.0f32, 0.0f32, 0.0f32)\n'
            '    assert b0 > 0.999f32 && b0 < 1.001f32\n'
            '    let b1 = lorentz_boost_x(1.0f32, 1.0f32, 0.5f32)\n'
            '    assert b1 > 2.998f32 && b1 < 3.002f32\n'
            '}\n'
        ),
    ),
    dict(
        name="4b_lorentz_boost_x_seeded",
        prompt=(
            "namespace sandbox\n\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (1.0f32 + t2) / (1.0f32 - t2)\n"
            "}\n\n"
            "pub fn cayley_sinh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (2.0f32 * t) / (1.0f32 - t2)\n"
            "}\n\n"
            "/// Applies SO+(1,1) Lorentz boost to x component: cosh * x + sinh * y.\n"
            "pub fn lorentz_boost_x(x: f32, y: f32, t: f32) -> f32 {\n"
            "    let c = cayley_cosh(t)\n"
            "    let s = cayley_sinh(t)\n"
        ),
        test=(
            'test "boost_x_seed_exact" {\n'
            '    let b0 = lorentz_boost_x(1.0f32, 0.0f32, 0.0f32)\n'
            '    assert b0 > 0.999f32 && b0 < 1.001f32\n'
            '    let b1 = lorentz_boost_x(1.0f32, 1.0f32, 0.5f32)\n'
            '    assert b1 > 2.998f32 && b1 < 3.002f32\n'
            '    let b2 = lorentz_boost_x(2.0f32, -1.0f32, 0.5f32)\n'
            '    assert b2 > 1.998f32 && b2 < 2.002f32\n'
            '}\n'
        ),
    ),
    # H1c + H2: Split-norm (Spin(2,1)) with clean vars a,b,c,d & Euclidean sibling!
    dict(
        name="5a_split_norm_clean_vars",
        prompt=(
            "namespace sandbox\n\n"
            "/// Euclidean 4D squared norm: a*a + b*b + c*c + d*d.\n"
            "pub fn euclid_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n"
            "    a * a + b * b + c * c + d * d\n"
            "}\n\n"
            "/// Split-quaternion (Spin(2,1)) indefinite norm: a*a + b*b - c*c - d*d.\n"
            "pub fn split_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n"
        ),
        test=(
            'test "split_clean_exact" {\n'
            '    let v = split_norm_sq(3.0f32, 4.0f32, 2.0f32, 1.0f32)\n'
            '    assert v > 19.99f32 && v < 20.01f32\n'
            '    let z = split_norm_sq(1.0f32, 0.0f32, 1.0f32, 0.0f32)\n'
            '    assert z > -0.001f32 && z < 0.001f32\n'
            '}\n'
        ),
    ),
    # Step 6: Full fused Lorentzian Cayley + Anchored Reset step (novel variant!)
    dict(
        name="6_fused_lorentz_kr_step",
        prompt=(
            "namespace sandbox\n\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (1.0f32 + t2) / (1.0f32 - t2)\n"
            "}\n\n"
            "pub fn cayley_sinh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (2.0f32 * t) / (1.0f32 - t2)\n"
            "}\n\n"
            "pub fn lerp_f32(a: f32, b: f32, alpha: f32) -> f32 {\n"
            "    (1.0f32 - alpha) * a + alpha * b\n"
            "}\n\n"
            "/// Fused Lorentzian Cayley boost + anchor reset on x component.\n"
            "pub fn lorentz_kr_x(x: f32, y: f32, t: f32, anchor: f32, alpha: f32) -> f32 {\n"
            "    let boosted = cayley_cosh(t) * x + cayley_sinh(t) * y\n"
        ),
        test=(
            'test "fused_exact" {\n'
            '    let r0 = lorentz_kr_x(1.0f32, 1.0f32, 0.5f32, 10.0f32, 0.0f32)\n'
            '    assert r0 > 2.998f32 && r0 < 3.002f32\n'
            '    let r1 = lorentz_kr_x(1.0f32, 1.0f32, 0.5f32, 11.0f32, 0.25f32)\n'
            '    assert r1 > 4.998f32 && r1 < 5.002f32\n'
            '}\n'
        ),
    ),
]


def main():
    prompts = [t["prompt"] for t in TASKS]
    draws = 16
    passing_bank = {}

    for arm_name, mem_mode in [("bare", 0), ("live_mem", 1)]:
        print(f"\n{'='*86}\nROUND 3 ARM={arm_name} (mem_mode={mem_mode}, pen=1.00, draws={draws})\n{'='*86}")
        frames, dt, info = run_batch(prompts, draws=draws, mem_mode=mem_mode, penalty=1.00, seed=77)
        print(f"Generated {len(frames)} completions in {dt:.2f}s | {info}")

        grade_jobs = []
        for ti, task in enumerate(TASKS):
            for d in range(draws):
                gen = frames[ti * draws + d]
                grade_jobs.append((task["prompt"] + gen, task["test"]))

        with ThreadPoolExecutor(max_workers=12) as ex:
            verdicts = list(ex.map(grade_one, grade_jobs))

        tot_chk = tot_pass = 0
        for ti, task in enumerate(TASKS):
            sub = verdicts[ti * draws : (ti + 1) * draws]
            n_pass = sum(1 for v, _ in sub if v == "PASS")
            n_chk = sum(1 for v, _ in sub if v in ("PASS", "test_fail", "timeout"))
            tot_chk += n_chk
            tot_pass += n_pass
            g_verdict, g_detail = sub[0]
            g_gen = frames[ti * draws]
            print(f"\n[{task['name']}] compile={n_chk:2d}/{draws}  PASS={n_pass:2d}/{draws}  greedy={g_verdict}")
            print("  greedy:", repr(g_gen[:170]))
            if n_pass > 0:
                pidx = next(d for d, (v, _) in enumerate(sub) if v == "PASS")
                pgen = frames[ti * draws + pidx]
                print(f"  PASSING (d{pidx}):\n    " + pgen.strip().replace("\n", "\n    "))
                passing_bank.setdefault(task["name"], (arm_name, pidx, pgen))
            else:
                # Show first compiling test_fail if any
                cf = [d for d, (v, _) in enumerate(sub) if v == "test_fail"]
                if cf:
                    d0 = cf[0]
                    print(f"  near-miss compiling (d{d0}): " + repr(frames[ti * draws + d0][:170]))
                else:
                    print(f"  greedy err: {g_detail}")
        print(f"\n>>> ARM={arm_name} TOTAL: compile={tot_chk}/{len(verdicts)}  PASS={tot_pass}/{len(verdicts)}")

    # Token-level microscope on 3 revealing prompts!
    print(f"\n{'='*86}\nTOKEN-LEVEL COGNITIVE MICROSCOPE (`gen_cpu --trace-topk 4`, greedy)\n{'='*86}")
    probes = [
        ("lerp_f32", TASKS[0]["prompt"]),
        ("spinor_energy_with_dot", TASKS[3]["prompt"]),
        ("lorentz_boost_x_seeded", TASKS[7]["prompt"]),
        ("split_norm_clean_vars", TASKS[8]["prompt"]),
        ("fused_lorentz_kr_step", TASKS[9]["prompt"]),
    ]
    for label, pr in probes:
        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".txt") as tf:
            tf.write(pr)
            pfile = tf.name
        try:
            r = subprocess.run(
                [GEN_CPU, "--load", CKPT, "--prompt-file", pfile,
                 "--max-tokens", "48", "--temp", "0.0", "--rep-pen", "1.0",
                 "--stop-brace", "--trace-topk", "4"],
                capture_output=True, text=True, check=True,
            )
            print(f"\n--- MICROSCOPE: {label} ---")
            print("OUT:", repr(r.stdout))
            lines = r.stderr.strip().splitlines()
            # Show the highest-entropy (most uncertain / dream-fork) steps!
            parsed = []
            for ln in lines:
                if "H=" in ln:
                    hval = float(ln.split("H=")[1].split("b")[0])
                    parsed.append((hval, ln))
            parsed.sort(reverse=True)
            print("Top-6 highest-entropy decision forks:")
            for _, ln in parsed[:6]:
                print("  " + ln)
        finally:
            os.unlink(pfile)

    print(f"\n{'='*86}\nPASSING SUMMARY ACROSS NOVEL HYPERBOLIC SPINOR KERNEL COMPONENTS\n{'='*86}")
    for k, (arm, d, gen) in passing_bank.items():
        print(f"  PASS {k:34s} (via {arm} d{d}): {gen.strip().splitlines()[0][:80]}")


if __name__ == "__main__":
    main()

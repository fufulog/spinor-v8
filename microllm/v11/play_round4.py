#!/usr/bin/env python3
"""
Round 4: Acting directly on the 5-Channel Causal Discovery!
Discovery: Coder-v3 has ΔEng = -0.070 BPB on OOD prose English, BUT ΔForm = +0.348 BPB on Blood-syntax
algebraic specs, while Base-10k retains 2x stronger in-context sibling transfer (ΔSibl = +0.205 vs +0.113).
Test BOTH `Base-10k` and `Coder-v3` x (`bare`, `live_mem`) on a 6-function NOVEL Hyperbolic Cayley SO+(1,1)
+ Split-Quaternion Spin(2,1) Spinor Kernel in real Blood 0.0.25, then assemble and run the full composed
model-written Blood kernel end-to-end with `/home/joseph/.local/bin/blood test`!
"""
import os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
CODE_BIN = os.path.join(MICRO, "runs/v8/build/code_v8_mem")
BLOOD = "/home/joseph/.local/bin/blood"
PKG_BLOOD = os.path.join(MICRO, "blood_eval/sandbox/package.blood")
CKPTS = [
    ("Base-10k", os.path.join(MICRO, "ckpts/blood_v7_6l_10k.bin")),
    ("Coder-v3", os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin")),
]


def run_batch(ckpt, prompts, draws=16, mem_mode=0, penalty=1.00, seed=101):
    with tempfile.TemporaryDirectory(prefix="c8_r4_") as td:
        pbin = os.path.join(td, "prompts.bin")
        obin = os.path.join(td, "out.bin")
        open(pbin, "wb").write(b"\x00".join(p.encode("utf-8") for p in prompts) + b"\x00")
        cmd = [
            CODE_BIN, ckpt, pbin, obin,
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
    sb = tempfile.mkdtemp(prefix="bld_r4_", dir="/tmp")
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
    dict(
        name="1_cayley_cosh",
        sig="pub fn cayley_cosh(t: f32) -> f32 {\n",
        prompt=(
            "namespace sandbox\n\n"
            "/// Computes let t2 = t * t; returns (1.0f32 + t2) / (1.0f32 - t2).\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
        ),
        test=(
            'test "cosh_ok" {\n'
            '    let c0 = cayley_cosh(0.0f32)\n'
            '    assert c0 > 0.999f32 && c0 < 1.001f32\n'
            '    let ch = cayley_cosh(0.5f32)\n'
            '    assert ch > 1.665f32 && ch < 1.668f32\n'
            '}\n'
        ),
    ),
    dict(
        name="2_cayley_sinh",
        sig="pub fn cayley_sinh(t: f32) -> f32 {\n",
        prompt=(
            "namespace sandbox\n\n"
            "/// Computes let t2 = t * t; returns (1.0f32 + t2) / (1.0f32 - t2).\n"
            "pub fn cayley_cosh(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (1.0f32 + t2) / (1.0f32 - t2)\n"
            "}\n\n"
            "/// Computes let t2 = t * t; returns (2.0f32 * t) / (1.0f32 - t2).\n"
            "pub fn cayley_sinh(t: f32) -> f32 {\n"
        ),
        test=(
            'test "sinh_ok" {\n'
            '    let s0 = cayley_sinh(0.0f32)\n'
            '    assert s0 > -0.001f32 && s0 < 0.001f32\n'
            '    let sh = cayley_sinh(0.5f32)\n'
            '    assert sh > 1.332f32 && sh < 1.335f32\n'
            '}\n'
        ),
    ),
    dict(
        name="3_lorentz_boost_x",
        sig="pub fn lorentz_boost_x(x: f32, y: f32, t: f32) -> f32 {\n",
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
            "/// Returns cayley_cosh(t) * x + cayley_sinh(t) * y.\n"
            "pub fn lorentz_boost_x(x: f32, y: f32, t: f32) -> f32 {\n"
        ),
        test=(
            'test "boost_x_ok" {\n'
            '    let b0 = lorentz_boost_x(1.0f32, 0.0f32, 0.0f32)\n'
            '    assert b0 > 0.999f32 && b0 < 1.001f32\n'
            '    let b1 = lorentz_boost_x(2.0f32, -1.0f32, 0.5f32)\n'
            '    assert b1 > 1.998f32 && b1 < 2.002f32\n'
            '}\n'
        ),
    ),
    dict(
        name="4_kr_blend",
        sig="pub fn kr_blend(a: f32, b: f32, t: f32) -> f32 {\n",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns (1.0f32 - t) * a + t * b.\n"
            "pub fn kr_blend(a: f32, b: f32, t: f32) -> f32 {\n"
        ),
        test=(
            'test "kr_blend_ok" {\n'
            '    let v0 = kr_blend(2.0f32, 10.0f32, 0.0f32)\n'
            '    assert v0 > 1.999f32 && v0 < 2.001f32\n'
            '    let v1 = kr_blend(2.0f32, 10.0f32, 0.25f32)\n'
            '    assert v1 > 3.999f32 && v1 < 4.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="5_split_norm_sq",
        sig="pub fn split_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns a * a + b * b + c * c + d * d.\n"
            "pub fn euclid_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n"
            "    a * a + b * b + c * c + d * d\n"
            "}\n\n"
            "/// Returns a * a + b * b - c * c - d * d.\n"
            "pub fn split_norm_sq(a: f32, b: f32, c: f32, d: f32) -> f32 {\n"
        ),
        test=(
            'test "split_norm_ok" {\n'
            '    let v = split_norm_sq(3.0f32, 4.0f32, 2.0f32, 1.0f32)\n'
            '    assert v > 19.99f32 && v < 20.01f32\n'
            '    let z = split_norm_sq(1.0f32, 0.0f32, 1.0f32, 0.0f32)\n'
            '    assert z > -0.001f32 && z < 0.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="6_spinor_energy",
        sig="pub fn spinor_energy(xs: [f32]) -> f32 {\n",
        prompt=(
            "namespace sandbox\n\n"
            "/// Computes sum += a[i] * b[i] for i in 0u64..a.len().\n"
            "pub fn dot_f32(a: [f32], b: [f32]) -> f32 {\n"
            "    let sum: f32 = 0.0f32\n"
            "    for i in 0u64..a.len() {\n"
            "        sum += a[i] * b[i]\n"
            "    }\n"
            "    sum\n"
            "}\n\n"
            "/// Computes sum += xs[i] * xs[i] for i in 0u64..xs.len().\n"
            "pub fn spinor_energy(xs: [f32]) -> f32 {\n"
        ),
        test=(
            'test "energy_ok" {\n'
            '    let a: Vec<f32> = [3.0f32, 4.0f32]\n'
            '    let e = spinor_energy(a.view_of())\n'
            '    assert e > 24.99f32 && e < 25.01f32\n'
            '    let b: Vec<f32> = [0.5f32, -0.5f32, 0.5f32, 0.5f32]\n'
            '    let e2 = spinor_energy(b.view_of())\n'
            '    assert e2 > 0.999f32 && e2 < 1.001f32\n'
            '}\n'
        ),
    ),
]


def main():
    prompts = [t["prompt"] for t in TASKS]
    draws = 16
    best_pass = {}

    for cname, cpath in CKPTS:
        for arm_name, mem_mode in [("bare", 0), ("live_mem", 1)]:
            tag = f"{cname}+{arm_name}"
            print(f"\n{'='*86}\nROUND 4: {tag} (draws={draws}, pen=1.00)\n{'='*86}")
            frames, dt, info = run_batch(cpath, prompts, draws=draws, mem_mode=mem_mode, penalty=1.00, seed=101)
            jobs = [(t["prompt"] + frames[ti * draws + d], t["test"])
                    for ti, t in enumerate(TASKS) for d in range(draws)]
            with ThreadPoolExecutor(max_workers=12) as ex:
                verdicts = list(ex.map(grade_one, jobs))

            tot_c = tot_p = tot_g = 0
            for ti, t in enumerate(TASKS):
                sub = verdicts[ti * draws : (ti + 1) * draws]
                nc = sum(1 for v, _ in sub if v in ("PASS", "test_fail", "timeout"))
                np = sum(1 for v, _ in sub if v == "PASS")
                gv = sub[0][0]
                tot_c += nc; tot_p += np; tot_g += (1 if gv == "PASS" else 0)
                print(f"  [{t['name']:18s}] compile={nc:2d}/{draws}  PASS={np:2d}/{draws}  greedy={gv}")
                if np > 0:
                    pidx = next(d for d, (v, _) in enumerate(sub) if v == "PASS")
                    pgen = frames[ti * draws + pidx]
                    print(f"     PASS ({tag} d{pidx}): {pgen.strip().replace(chr(10), ' | ')[:140]}")
                    if t["name"] not in best_pass or (pidx == 0 and best_pass[t["name"]][1] > 0):
                        best_pass[t["name"]] = (tag, pidx, t["sig"] + pgen)
                else:
                    print(f"     greedy: {repr(frames[ti * draws][:130])}")
            print(f"  >>> {tag} TOTAL: compile={tot_c}/{len(verdicts)}  PASS={tot_p}/{len(verdicts)}  greedy_pass={tot_g}/{len(TASKS)}  ({dt:.2f}s)")

    print(f"\n{'='*86}\nCOMPOSED MODEL-WRITTEN NOVEL HYPERBOLIC SPINOR KERNEL ({len(best_pass)}/{len(TASKS)} FUNCTIONS)\n{'='*86}")
    for t in TASKS:
        if t["name"] in best_pass:
            tag, d, fn_src = best_pass[t["name"]]
            print(f"\n// Authored by 41.2M model ({tag}, draw d{d}):\n{fn_src.strip()}")

    if len(best_pass) == len(TASKS):
        out_dir = os.path.join(MICRO, "v11/novel_spinor_blood")
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy(PKG_BLOOD, os.path.join(out_dir, "package.blood"))
        parts = ["namespace sandbox\n"]
        for t in TASKS:
            tag, d, fn_src = best_pass[t["name"]]
            parts.append(f"// Model-authored ({tag}, draw d{d}):\n{fn_src.strip()}\n")
        parts.append(
            '// End-to-end physics invariants of the model-authored SO+(1,1) / Spin(2,1) kernel:\n'
            'test "lorentz_cayley_invariants" {\n'
            '    // 1. Hyperbolic identity: cosh(t)^2 - sinh(t)^2 == 1\n'
            '    let c = cayley_cosh(0.5f32)\n'
            '    let s = cayley_sinh(0.5f32)\n'
            '    let id = c * c - s * s\n'
            '    assert id > 0.999f32 && id < 1.001f32\n'
            '    // 2. SO+(1,1) Lorentz boost preserves Minkowski form x^2 - y^2\n'
            '    let x0 = 3.0f32\n'
            '    let y0 = 1.0f32\n'
            '    let x1 = lorentz_boost_x(x0, y0, 0.4f32)\n'
            '    let y1 = lorentz_boost_x(y0, x0, 0.4f32)\n'
            '    let inv0 = x0 * x0 - y0 * y0\n'
            '    let inv1 = x1 * x1 - y1 * y1\n'
            '    assert (inv1 - inv0) > -0.002f32 && (inv1 - inv0) < 0.002f32\n'
            '    // 3. Anchored KR reset blends boosted state toward anchor\n'
            '    let x_kr = kr_blend(x1, 0.0f32, 0.25f32)\n'
            '    assert x_kr > 0.74f32 * x1 && x_kr < 0.76f32 * x1\n'
            '    // 4. Split-quaternion Spin(2,1) indefinite norm & Euclidean energy\n'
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
        print(f"\n>>> END-TO-END COMPOSED BLOOD KERNEL TEST ({lib_path}): rc={r.returncode}")
        print(r.stdout.strip())
        if r.stderr.strip():
            print(r.stderr.strip())


if __name__ == "__main__":
    main()

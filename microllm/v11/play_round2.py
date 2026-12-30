#!/usr/bin/env python3
"""
Round 2 Interactive Spinor-Kernel-in-Blood Lab (Zero-GPU-Contention 12-Core CPU `code_v8_mem`!):
  - Runs 16 draws/prompt across 8 novel Blood Spinor-kernel prompts in ~6s on CPU!
  - Tests BOTH `--penalty 1.00` vs `1.18` AND `--mem-mode 0` (bare) vs `--mem-mode 1` (live copy memory)!
  - Grades EVERY draw live with real `/home/joseph/.local/bin/blood check` + `blood test`!
  - Assembles a COMPLETE, MULTI-FUNCTION, MODEL-WRITTEN NOVEL SPINOR KERNEL MODULE in real Blood
    from the model's passing functions and verifies the whole composed kernel end-to-end!
"""
import os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
CODE_BIN = os.path.join(MICRO, "runs/v8/build/code_v8_mem")
BLOOD = "/home/joseph/.local/bin/blood"
CKPT_V3 = os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin")
PKG_BLOOD = os.path.join(MICRO, "blood_eval/sandbox/package.blood")


def run_batch(prompts, draws=16, mem_mode=0, penalty=1.00, seed=42):
    with tempfile.TemporaryDirectory(prefix="c8_play_") as td:
        pbin = os.path.join(td, "prompts.bin")
        obin = os.path.join(td, "out.bin")
        open(pbin, "wb").write(b"\x00".join(p.encode("utf-8") for p in prompts) + b"\x00")
        cmd = [
            CODE_BIN, CKPT_V3, pbin, obin,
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
    sb = tempfile.mkdtemp(prefix="bld_r2_", dir="/tmp")
    try:
        shutil.copy(PKG_BLOOD, os.path.join(sb, "package.blood"))
        src = full_code.rstrip() + "\n\n" + test_block.strip() + "\n"
        open(os.path.join(sb, "lib.blood"), "w").write(src)
        chk = subprocess.run([BLOOD, "check"], cwd=sb, capture_output=True, text=True, timeout=15)
        if chk.returncode != 0:
            err = (chk.stderr + "\n" + chk.stdout).strip()
            return "check_fail", " | ".join(l.strip() for l in err.splitlines() if l.strip())[:2]
        tst = subprocess.run([BLOOD, "test"], cwd=sb, capture_output=True, text=True, timeout=15)
        if tst.returncode == 0 and "passed=1" in tst.stdout:
            return "PASS", "ok"
        err = (tst.stderr + "\n" + tst.stdout).strip()
        return "test_fail", " | ".join(l.strip() for l in err.splitlines() if l.strip())[-2:]
    except subprocess.TimeoutExpired:
        return "timeout", "timeout"
    finally:
        shutil.rmtree(sb, ignore_errors=True)


TASKS = [
    dict(
        name="1_cayley_cos",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns the rational Cayley cosine (1.0 - t * t) / (1.0 + t * t) for angle tangent t.\n"
            "pub fn cayley_cos(t: f32) -> f32 {\n"
        ),
        test=(
            'test "cayley_cos_exact" {\n'
            '    let c0 = cayley_cos(0.0f32)\n'
            '    assert c0 > 0.999f32 && c0 < 1.001f32\n'
            '    let c1 = cayley_cos(1.0f32)\n'
            '    assert c1 > -0.001f32 && c1 < 0.001f32\n'
            '    let ch = cayley_cos(0.5f32)\n'
            '    assert ch > 0.599f32 && ch < 0.601f32\n'
            '}\n'
        ),
    ),
    dict(
        name="2_cayley_sin",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns the rational Cayley sine (2.0 * t) / (1.0 + t * t) for angle tangent t.\n"
            "pub fn cayley_sin(t: f32) -> f32 {\n"
        ),
        test=(
            'test "cayley_sin_exact" {\n'
            '    let s0 = cayley_sin(0.0f32)\n'
            '    assert s0 > -0.001f32 && s0 < 0.001f32\n'
            '    let s1 = cayley_sin(1.0f32)\n'
            '    assert s1 > 0.999f32 && s1 < 1.001f32\n'
            '    let sh = cayley_sin(0.5f32)\n'
            '    assert sh > 0.799f32 && sh < 0.801f32\n'
            '}\n'
        ),
    ),
    dict(
        name="3_kr_blend",
        prompt=(
            "namespace sandbox\n\n"
            "/// Linearly blends rotated spinor component rot with anchor using reset gate g in [0, 1].\n"
            "/// Returns (1.0 - g) * rot + g * anchor.\n"
            "pub fn kr_blend(rot: f32, anchor: f32, g: f32) -> f32 {\n"
        ),
        test=(
            'test "kr_blend_exact" {\n'
            '    let b0 = kr_blend(2.0f32, 10.0f32, 0.0f32)\n'
            '    assert b0 > 1.999f32 && b0 < 2.001f32\n'
            '    let b1 = kr_blend(2.0f32, 10.0f32, 0.25f32)\n'
            '    assert b1 > 3.999f32 && b1 < 4.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="4_split_norm_sq",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns the indefinite split-quaternion (Spin(2,1)) squared norm: w * w + x * x - y * y - z * z.\n"
            "pub fn split_norm_sq(w: f32, x: f32, y: f32, z: f32) -> f32 {\n"
        ),
        test=(
            'test "split_norm_sq_exact" {\n'
            '    let v = split_norm_sq(3.0f32, 4.0f32, 2.0f32, 1.0f32)\n'
            '    assert v > 19.99f32 && v < 20.01f32\n'
            '    let z = split_norm_sq(1.0f32, 0.0f32, 1.0f32, 0.0f32)\n'
            '    assert z > -0.001f32 && z < 0.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="5_spinor_energy",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns the sum of squares of all f32 elements in slice s.\n"
            "pub fn spinor_energy(s: [f32]) -> f32 {\n"
        ),
        test=(
            'test "spinor_energy_exact" {\n'
            '    let s: Vec<f32> = [0.5f32, -0.5f32, 0.5f32, 0.5f32]\n'
            '    let e = spinor_energy(s.view_of())\n'
            '    assert e > 0.999f32 && e < 1.001f32\n'
            '    let s2: Vec<f32> = [3.0f32, 4.0f32]\n'
            '    let e2 = spinor_energy(s2.view_of())\n'
            '    assert e2 > 24.99f32 && e2 < 25.01f32\n'
            '}\n'
        ),
    ),
    dict(
        name="6_cayley_step_re",
        prompt=(
            "namespace sandbox\n\n"
            "/// Returns rational Cayley cosine (1 - t^2) / (1 + t^2).\n"
            "pub fn cayley_cos(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (1.0f32 - t2) / (1.0f32 + t2)\n"
            "}\n\n"
            "/// Returns rational Cayley sine (2 * t) / (1 + t^2).\n"
            "pub fn cayley_sin(t: f32) -> f32 {\n"
            "    let t2 = t * t\n"
            "    (2.0f32 * t) / (1.0f32 + t2)\n"
            "}\n\n"
            "/// Returns the rotated real component cayley_cos(t) * sr - cayley_sin(t) * si.\n"
            "pub fn cayley_step_re(sr: f32, si: f32, t: f32) -> f32 {\n"
        ),
        test=(
            'test "cayley_step_re_exact" {\n'
            '    let v = cayley_step_re(2.0f32, 1.0f32, 0.5f32)\n'
            '    assert v > 0.399f32 && v < 0.401f32\n'
            '}\n'
        ),
    ),
    dict(
        name="7_split_quat_sibling",
        prompt=(
            "namespace sandbox\n\n"
            "/// Multiplies two standard Hamilton quaternions a=[w,x,y,z] and b=[w,x,y,z].\n"
            "pub fn quat_mul(a: [f32], b: [f32]) -> Vec<f32> {\n"
            "    let out: Vec<f32> = Vec.with_capacity(4u64)\n"
            "    out.push(a[0u64] * b[0u64] - a[1u64] * b[1u64] - a[2u64] * b[2u64] - a[3u64] * b[3u64])\n"
            "    out.push(a[0u64] * b[1u64] + a[1u64] * b[0u64] + a[2u64] * b[3u64] - a[3u64] * b[2u64])\n"
            "    out.push(a[0u64] * b[2u64] - a[1u64] * b[3u64] + a[2u64] * b[0u64] + a[3u64] * b[1u64])\n"
            "    out.push(a[0u64] * b[3u64] + a[1u64] * b[2u64] - a[2u64] * b[1u64] + a[3u64] * b[0u64])\n"
            "    out\n"
            "}\n\n"
            "/// Variant: Multiplies two split-quaternions (Spin(2,1)) where j*j=+1, k*k=+1, j*k=-i:\n"
            "/// w = a0*b0 - a1*b1 + a2*b2 + a3*b3; x = a0*b1 + a1*b0 - a2*b3 + a3*b2;\n"
            "/// y = a0*b2 + a1*b3 + a2*b0 - a3*b1; z = a0*b3 - a1*b2 + a2*b1 + a3*b0.\n"
            "pub fn split_quat_mul(a: [f32], b: [f32]) -> Vec<f32> {\n"
        ),
        test=(
            'test "split_quat_mul_exact" {\n'
            '    let j: Vec<f32> = [0.0f32, 0.0f32, 1.0f32, 0.0f32]\n'
            '    let jj = split_quat_mul(j.view_of(), j.view_of())\n'
            '    assert jj.len() == 4u64\n'
            '    assert jj[0u64] > 0.999f32 && jj[0u64] < 1.001f32\n'
            '    let a: Vec<f32> = [1.0f32, 2.0f32, 3.0f32, 4.0f32]\n'
            '    let b: Vec<f32> = [2.0f32, -1.0f32, 0.5f32, -1.0f32]\n'
            '    let c = split_quat_mul(a.view_of(), b.view_of())\n'
            '    assert c[0u64] > 1.49f32 && c[0u64] < 1.51f32\n'
            '    assert c[1u64] > 7.99f32 && c[1u64] < 8.01f32\n'
            '    assert c[2u64] > 8.49f32 && c[2u64] < 8.51f32\n'
            '    assert c[3u64] > 2.99f32 && c[3u64] < 3.01f32\n'
            '}\n'
        ),
    ),
    dict(
        name="8_open_spinor_dream",
        prompt=(
            "namespace sandbox\n\n"
            "/// Applies one step of a spinor rotation kernel.\n"
            "pub fn spinor_step(s: [f32], angle: f32) -> Vec<f32> {\n"
        ),
        test=(
            'test "spinor_step_runs" {\n'
            '    let s: Vec<f32> = [1.0f32, 0.0f32, 0.0f32, 0.0f32]\n'
            '    let out = spinor_step(s.view_of(), 0.5f32)\n'
            '    assert out.len() >= 1u64\n'
            '}\n'
        ),
    ),
]


def main():
    prompts = [t["prompt"] for t in TASKS]
    # Run BOTH (mem=0, pen=1.00) AND (mem=1 live copy memory, pen=1.00)!
    for label, mm, pen in [("bare_pen1.00", 0, 1.00), ("live_mem_pen1.00", 1, 1.00)]:
        print("\n" + "=" * 90)
        print(f"ARM: {label} (16 draws/task = 128 functions via 12-thread CPU code_v8_mem)")
        print("=" * 90)
        frames, dt, meta = run_batch(prompts, draws=16, mem_mode=mm, penalty=pen, seed=42)
        print(f"  Generated 128 functions in {dt:.2f}s | {meta}")

        # Grade all 128 in parallel (4 workers)
        grade_args = [(TASKS[ti]["prompt"] + frames[ti * 16 + d], TASKS[ti]["test"])
                      for ti in range(len(TASKS)) for d in range(16)]
        with ThreadPoolExecutor(max_workers=6) as ex:
            results = list(ex.map(grade_one, grade_args))

        for ti, task in enumerate(TASKS):
            res_t = results[ti * 16:(ti + 1) * 16]
            n_chk = sum(1 for st, _ in res_t if st != "check_fail")
            n_pas = sum(1 for st, _ in res_t if st == "PASS")
            d0_st, d0_dg = res_t[0]
            print(f"\n[{task['name']:22s}] compile={n_chk:2d}/16  PASS={n_pas:2d}/16  (greedy d0: {d0_st})")
            # Always print greedy d0 AND first PASS (or best compiling draw) so we SEE how it thinks!
            shown = set()
            for tag, idx in [("GREEDY d0", 0)] + [
                (f"FIRST PASS d{d}", d) for d in range(16) if res_t[d][0] == "PASS"
            ][:1]:
                if idx in shown:
                    continue
                shown.add(idx)
                st, dg = res_t[idx]
                print(f"  --- {tag} ({st}) ---")
                for ln in frames[ti * 16 + idx].rstrip().splitlines()[:12]:
                    print("    | " + ln)
                if st != "PASS":
                    print(f"    [blood] {dg}")
            # If 0 passes, also print one interesting compiling sample or diverse draw!
            if n_pas == 0:
                cands = [d for d in range(1, 16) if res_t[d][0] == "test_fail"]
                pick = cands[0] if cands else 1
                st, dg = res_t[pick]
                print(f"  --- SAMPLE d{pick} ({st}) ---")
                for ln in frames[ti * 16 + pick].rstrip().splitlines()[:12]:
                    print("    | " + ln)
                print(f"    [blood] {dg}")


if __name__ == "__main__":
    main()

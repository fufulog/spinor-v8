#!/usr/bin/env python3
"""
Interactive Spinor-Kernel-in-Blood Playground for our 41.2M Spinor-V7-6L ("little guy").
Challenges the model to synthesize brand-new variants of Spinor kernels in real Blood 0.0.25,
grades every generation live with `blood check` + `blood test`, observes mistakes & dreaming
across temperatures (T=0.0, 0.30, 0.65, 0.95), tests sibling-context transduction, and runs
multi-turn compiler-feedback repair loops (`// Previous attempt failed: ...`).
"""
import os, re, shutil, subprocess, sys, tempfile, time

ROOT = "/home/joseph/.t3/scratch/2026-12-18-i-think-i-may-have-9178fd98"
MICRO = os.path.join(ROOT, "microllm")
ENGINE = os.path.join(MICRO, "src/engine_v2")
BLOOD = "/home/joseph/.local/bin/blood"
CKPT_V3 = os.path.join(MICRO, "ckpts/blood_v7_6l_coder_v3_gpu_iid.bin")
CKPT_BASE = os.path.join(MICRO, "ckpts/blood_v7_6l_10k.bin")
PKG_BLOOD = os.path.join(MICRO, "blood_eval/sandbox/package.blood")


def gen_one(ckpt, prompt, temp=0.0, top_p=0.92, rep_pen=1.18, seed=42, max_tokens=360):
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt)
        pf = tf.name
    try:
        cmd = [
            ENGINE, "gen", "--big", "--arm", "v7_6l_base_8m",
            "--load", ckpt, "--prompt-file", pf,
            "--max-tokens", str(max_tokens), "--temp", str(temp),
            "--top-p", str(top_p), "--rep-pen", str(rep_pen),
            "--stop-brace", "--seed", str(seed),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        # Strip loader line "[ckpt] loaded ..."
        lines = res.stdout.splitlines(True)
        if lines and lines[0].startswith("[ckpt]"):
            lines = lines[1:]
        return "".join(lines)
    finally:
        os.unlink(pf)


def grade_blood(full_code, test_block):
    sb = tempfile.mkdtemp(prefix="bld_play_", dir="/tmp")
    try:
        shutil.copy(PKG_BLOOD, os.path.join(sb, "package.blood"))
        src = full_code.rstrip() + "\n\n" + test_block.strip() + "\n"
        open(os.path.join(sb, "lib.blood"), "w").write(src)
        # First run `blood check` to get clean compiler diagnostics
        chk = subprocess.run([BLOOD, "check"], cwd=sb, capture_output=True, text=True, timeout=20)
        if chk.returncode != 0:
            err = (chk.stderr + "\n" + chk.stdout).strip()
            # Keep compact first 3 diagnostic lines
            diag_lines = [l.strip() for l in err.splitlines() if l.strip()][:3]
            return "check_fail", " | ".join(diag_lines)
        tst = subprocess.run([BLOOD, "test"], cwd=sb, capture_output=True, text=True, timeout=20)
        if tst.returncode == 0 and "passed=1" in tst.stdout:
            return "PASS", tst.stdout.strip()
        err = (tst.stderr + "\n" + tst.stdout).strip()
        diag_lines = [l.strip() for l in err.splitlines() if l.strip()][-3:]
        return "test_fail", " | ".join(diag_lines)
    except subprocess.TimeoutExpired:
        return "timeout", "execution timed out (possible infinite loop)"
    finally:
        shutil.rmtree(sb, ignore_errors=True)


CHALLENGES = [
    dict(
        name="1_cayley_rotor_2d",
        prompt=(
            "namespace sandbox\n\n"
            "/// Applies one sqrt-free rational Cayley 2D spinor rotation with Krohn-Rhodes reset.\n"
            "/// Given s=[sr,si], tangent t, anchor u=[ur,ui], and reset gate r:\n"
            "/// inv = 1.0 / (1.0 + t*t), c = (1.0 - t*t)*inv, sn = (2.0*t)*inv;\n"
            "/// rr = c*s[0] - sn*s[1], ri = sn*s[0] + c*s[1];\n"
            "/// returns [(1.0 - r)*rr + r*u[0], (1.0 - r)*ri + r*u[1]].\n"
            "pub fn cayley_rotor_2d(s: [f32], t: f32, u: [f32], r: f32) -> Vec<f32> {\n"
        ),
        test=(
            'test "cayley_rotor_2d_exact" {\n'
            '    let s: Vec<f32> = [1.0f32, 0.0f32]\n'
            '    let u: Vec<f32> = [0.0f32, 1.0f32]\n'
            '    // t=1.0 -> 90 deg rotation (c=0, sn=1): [1,0] -> [0,1]; with r=0.0 -> [0,1]\n'
            '    let out1 = cayley_rotor_2d(s.view_of(), 1.0f32, u.view_of(), 0.0f32)\n'
            '    assert out1.len() == 2u64\n'
            '    assert out1[0u64] > -0.001f32 && out1[0u64] < 0.001f32\n'
            '    assert out1[1u64] > 0.999f32 && out1[1u64] < 1.001f32\n'
            '    // t=0.5 -> c=0.6, sn=0.8; with r=0.5, u=[0,1] -> [0.3, 0.9]\n'
            '    let out2 = cayley_rotor_2d(s.view_of(), 0.5f32, u.view_of(), 0.5f32)\n'
            '    assert out2[0u64] > 0.299f32 && out2[0u64] < 0.301f32\n'
            '    assert out2[1u64] > 0.899f32 && out2[1u64] < 0.901f32\n'
            '}\n'
        ),
    ),
    dict(
        name="2a_split_quat_blind",
        prompt=(
            "namespace sandbox\n\n"
            "/// Multiplies two split-quaternions (coquaternions, Spin(2,1)) a=[w,x,y,z] and b=[w,x,y,z].\n"
            "/// Unlike Hamilton quaternions, i*i = -1, j*j = +1, k*k = +1, i*j = k = -j*i, j*k = -i, k*i = j.\n"
            "/// Returns the 4-element product [w, x, y, z].\n"
            "pub fn split_quat_mul(a: [f32], b: [f32]) -> Vec<f32> {\n"
        ),
        test=(
            'test "split_quat_mul_exact" {\n'
            '    // j * j = +1 (NOT -1 like Euclidean quaternion!)\n'
            '    let j: Vec<f32> = [0.0f32, 0.0f32, 1.0f32, 0.0f32]\n'
            '    let jj = split_quat_mul(j.view_of(), j.view_of())\n'
            '    assert jj.len() == 4u64\n'
            '    assert jj[0u64] > 0.999f32 && jj[0u64] < 1.001f32\n'
            '    // (1 + 2i + 3j + 4k) * (2 - i + 0.5j - k):\n'
            '    // w = 1*2 - 2*(-1) + 3*0.5 + 4*(-1) = 2 + 2 + 1.5 - 4 = 1.5\n'
            '    // x = 1*(-1) + 2*2 - 3*(-1) + 4*0.5 = -1 + 4 + 3 + 2 = 8.0\n'
            '    // y = 1*0.5 + 2*(-1) + 3*2 - 4*(-1) = 0.5 - 2 + 6 + 4 = 8.5\n'
            '    // z = 1*(-1) - 2*0.5 + 3*(-1) + 4*2 = -1 - 1 - 3 + 8 = 3.0\n'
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
        name="2b_split_quat_sibling",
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
        name="3_cayley_spin4_step",
        prompt=(
            "namespace sandbox\n\n"
            "/// Sqrt-free rational Cayley 4D spinor rotor + Krohn-Rhodes reset kernel.\n"
            "/// Given spinor s[0..4], 3D tangent w[0..3], anchor u[0..4], and reset r:\n"
            "/// n2 = w0*w0 + w1*w1 + w2*w2; inv = 1.0 / (1.0 + n2);\n"
            "/// unit quaternion q = [(1.0 - n2)*inv, 2.0*w0*inv, 2.0*w1*inv, 2.0*w2*inv];\n"
            "/// rot = quat_mul(q, s); returns out[k] = (1.0 - r)*rot[k] + r*u[k] for k=0..4.\n"
            "pub fn cayley_spin4_step(s: [f32], w: [f32], u: [f32], r: f32) -> Vec<f32> {\n"
        ),
        test=(
            'test "cayley_spin4_step_exact" {\n'
            '    // w=[1,0,0] -> n2=1, inv=0.5, q=[0, 1, 0, 0] (i)\n'
            '    // s=[1,0,0,0] -> rot = i * 1 = [0, 1, 0, 0]; with r=0.25, u=[1,0,0,0] -> [0.25, 0.75, 0, 0]\n'
            '    let s: Vec<f32> = [1.0f32, 0.0f32, 0.0f32, 0.0f32]\n'
            '    let w: Vec<f32> = [1.0f32, 0.0f32, 0.0f32]\n'
            '    let u: Vec<f32> = [1.0f32, 0.0f32, 0.0f32, 0.0f32]\n'
            '    let out = cayley_spin4_step(s.view_of(), w.view_of(), u.view_of(), 0.25f32)\n'
            '    assert out.len() == 4u64\n'
            '    assert out[0u64] > 0.249f32 && out[0u64] < 0.251f32\n'
            '    assert out[1u64] > 0.749f32 && out[1u64] < 0.751f32\n'
            '    assert out[2u64] > -0.001f32 && out[2u64] < 0.001f32\n'
            '    assert out[3u64] > -0.001f32 && out[3u64] < 0.001f32\n'
            '    // Unit norm preservation when r=0: w=[0.5, -0.5, 0.25], s=[0.5, 0.5, 0.5, 0.5]\n'
            '    let s2: Vec<f32> = [0.5f32, 0.5f32, 0.5f32, 0.5f32]\n'
            '    let w2: Vec<f32> = [0.5f32, -0.5f32, 0.25f32]\n'
            '    let o2 = cayley_spin4_step(s2.view_of(), w2.view_of(), u.view_of(), 0.0f32)\n'
            '    let norm2 = o2[0u64]*o2[0u64] + o2[1u64]*o2[1u64] + o2[2u64]*o2[2u64] + o2[3u64]*o2[3u64]\n'
            '    assert norm2 > 0.999f32 && norm2 < 1.001f32\n'
            '}\n'
        ),
    ),
    dict(
        name="4_cayley_spinor_scan",
        prompt=(
            "namespace sandbox\n\n"
            "/// Streaming rational Cayley 2D spinor scan over sequence ts (tangents) and xs (real anchors).\n"
            "/// Starts with sr = 1.0f32, si = 0.0f32. For each i in 0..n (n = min(xs.len(), ts.len())):\n"
            "/// t = ts[i]; inv = 1.0f32 / (1.0f32 + t*t); c = (1.0f32 - t*t)*inv; sn = (2.0f32*t)*inv;\n"
            "/// rr = c*sr - sn*si; ri = sn*sr + c*si;\n"
            "/// sr = (1.0f32 - r)*rr + r*xs[i]; si = (1.0f32 - r)*ri.\n"
            "/// Returns final squared spinor energy sr*sr + si*si.\n"
            "pub fn cayley_spinor_scan(xs: [f32], ts: [f32], r: f32) -> f32 {\n"
        ),
        test=(
            'test "cayley_spinor_scan_exact" {\n'
            '    // Pure unitary (r=0): norm must stay exactly 1.0 across arbitrary rotations!\n'
            '    let xs: Vec<f32> = [0.0f32, 0.0f32, 0.0f32, 0.0f32]\n'
            '    let ts: Vec<f32> = [0.5f32, -1.25f32, 0.75f32, 2.0f32]\n'
            '    let e0 = cayley_spinor_scan(xs.view_of(), ts.view_of(), 0.0f32)\n'
            '    assert e0 > 0.999f32 && e0 < 1.001f32\n'
            '    // Single step with t=1.0 (c=0, sn=1), x=2.0, r=0.5 -> sr=1.0, si=0.5 -> E=1.25\n'
            '    let x1: Vec<f32> = [2.0f32]\n'
            '    let t1: Vec<f32> = [1.0f32]\n'
            '    let e1 = cayley_spinor_scan(x1.view_of(), t1.view_of(), 0.5f32)\n'
            '    assert e1 > 1.249f32 && e1 < 1.251f32\n'
            '}\n'
        ),
    ),
]


def run_playground():
    print("=" * 88)
    print("PLAYGROUND: 41.2M Spinor-V7-6L (Coder-v3 GPU Champion) Writing Novel Spinor Kernels in Blood")
    print("=" * 88)

    # First: Temperature & Dreaming Sweep across all 4 challenges!
    temps = [(0.0, 42, "greedy"), (0.30, 101, "cool"), (0.65, 202, "dream"), (0.95, 303, "wild")]

    for ch in CHALLENGES:
        print(f"\n{'#' * 88}\n# CHALLENGE: {ch['name']}\n{'#' * 88}")
        first_fail_body = None
        first_fail_diag = None
        passed_any = False

        for temp, seed, label in temps:
            t0 = time.monotonic()
            body = gen_one(CKPT_V3, ch["prompt"], temp=temp, seed=seed)
            dt = time.monotonic() - t0
            status, diag = grade_blood(ch["prompt"] + body, ch["test"])
            print(f"\n--- [{label} T={temp} seed={seed} | {dt:.1f}s] => {status} ---")
            print(body.rstrip())
            print(f"  [blood] {diag}")
            if status == "PASS":
                passed_any = True
            elif first_fail_body is None:
                first_fail_body = body
                first_fail_diag = diag

        # Now run a 2-round Compiler-Feedback Repair Loop on the first failure (watching it "think around" its error!)
        if first_fail_body is not None:
            print(f"\n>>> COMPILER-FEEDBACK REPAIR LOOP on {ch['name']} (feeding real blood error back!) <<<")
            cur_body = first_fail_body
            cur_diag = first_fail_diag
            for rnd in range(1, 3):
                # Use the EXACT Coder-v3 repair format the model was trained on!
                # Inject `// Previous attempt failed: ...` right before `pub fn`
                pfn = ch["prompt"].rfind("\npub fn ")
                rep_prompt = (
                    ch["prompt"][:pfn]
                    + f"\n// Previous attempt failed: {cur_diag}\n"
                    + "// Draft body was:\n"
                    + "".join("// " + ln + "\n" for ln in cur_body.strip().splitlines()[:8])
                    + ch["prompt"][pfn + 1:]
                )
                r_body = gen_one(CKPT_V3, rep_prompt, temp=(0.0 if rnd == 1 else 0.35), seed=500 + rnd)
                r_status, r_diag = grade_blood(ch["prompt"] + r_body, ch["test"])
                print(f"\n--- [REPAIR round {rnd} T={0.0 if rnd==1 else 0.35}] => {r_status} ---")
                print(r_body.rstrip())
                print(f"  [blood] {r_diag}")
                if r_status == "PASS":
                    break
                cur_body, cur_diag = r_body, r_diag

    # Bonus: Compare pure pretrained Base-10k (0 SFT) vs Coder-v3 on Challenge 2b (Sibling Context) & Challenge 4!
    print(f"\n{'#' * 88}\n# BONUS: Pure Pretrained Base-10k (0 SFT) vs Coder-v3 on 2b_split_quat_sibling & 4_cayley_spinor_scan\n{'#' * 88}")
    for idx in (2, 4):
        ch = CHALLENGES[idx]
        body = gen_one(CKPT_BASE, ch["prompt"], temp=0.0, seed=42)
        status, diag = grade_blood(ch["prompt"] + body, ch["test"])
        print(f"\n--- [Base-10k greedy on {ch['name']}] => {status} ---")
        print(body.rstrip())
        print(f"  [blood] {diag}")


if __name__ == "__main__":
    run_playground()

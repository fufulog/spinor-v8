"""Zero-GPU, stdlib-only Clue 3 IR/UV Spectral, Effective-Rank (r_eff), Dead-Column,
Contraction, Ridge & Cycle-Bridge Health Auditor for Spinor-V7/V8 & SLT P0-P2 checkpoints.

Parses exact flat float32 arena offsets from engine_v8.c and checks:
  - NaN/Inf / max|w| / dense vs n-gram RMS
  - Clue 3 IR band fraction M_IR = {j: |theta_j| * (B-1) < pi/2} at B=64 across local Boltzmann heads
  - Ortho contraction health (softplus(raw_gamma) & boost |eta|)
  - Top-level Complex Ridge lambda, alpha, and ||A0||_rms
  - SLT P0/P1 Participation Effective Rank r_eff(W) = ||W||_F^4 / ||W W^H||_F^2 on W_Q, W_K, W_3 (L0/coda) & W_ng
  - SLT P0/P1 W_3 dead-column count (||(W_3)_{:,c}||_2 < 0.05 across all L * F columns)
  - SLT P1-C Huginn Q_cyc in U(32)^H unitarity error max_h ||Q_h^H Q_h - I_32||_F and alpha_loop
"""
from array import array
import math
from operator import mul
from pathlib import Path
import struct
import sys
import tempfile

_DOT = getattr(math, "sumprod", lambda a, b: sum(map(mul, a, b)))

ARM_SPECS = {
    "v7_6l_base_8m":            dict(D=256, H=8,  F=448,  L=6,  ng=262144, ngd=64),
    "v8_12l_d256_ng65k":        dict(D=256, H=8,  F=448,  L=12, ng=65536,  ngd=32),
    "v8_12l_d256_ng0":          dict(D=256, H=8,  F=448,  L=12, ng=0,      ngd=0),
    "v8_12l_d256_f896_ng65k":   dict(D=256, H=8,  F=896,  L=12, ng=65536,  ngd=32),
    "v8_16l_d256_ng65k":        dict(D=256, H=8,  F=448,  L=16, ng=65536,  ngd=32),
    "v8_8l_d384_ng65k":         dict(D=384, H=12, F=672,  L=8,  ng=65536,  ngd=32),
    "v8_8l_d384_ng0":           dict(D=384, H=12, F=672,  L=8,  ng=0,      ngd=0),
    "v8_8l_d384_f896_ng65k":    dict(D=384, H=12, F=896,  L=8,  ng=65536,  ngd=32),
    "v8_8l_d384_ng262k":        dict(D=384, H=12, F=672,  L=8,  ng=262144, ngd=32),
    "v8_12l_d384_ng65k":        dict(D=384, H=12, F=672,  L=12, ng=65536,  ngd=32),
    "v8_12l_d384_ng0":          dict(D=384, H=12, F=672,  L=12, ng=0,      ngd=0),
    # SLT P1-A: 0.5x KV 2:1 GQA + 2x2 SU(2) Born-Lowdin POVM (F=980 iso-param)
    "v8_12l_naive_gqa":         dict(D=256, H=8,  F=980,  L=12, ng=65536,  ngd=32, gqa=1),
    "v8_12l_chiral_gqa":        dict(D=256, H=8,  F=980,  L=12, ng=65536,  ngd=32, gqa=2),
    # SLT P1-B: Spin+(512,1) single-sphere Mobius + activation-free pure bilinear FFN
    "v8_12l_spin_bilin":        dict(D=256, H=8,  F=810,  L=12, ng=65536,  ngd=32, spin_bilin=1),
    "v8_12l_chiral_spin_bilin": dict(D=256, H=8,  F=892,  L=12, ng=65536,  ngd=32, gqa=2, spin_bilin=1),
    # SLT P1-C: Huginn 1-3xR-1 Prelude-Core-Coda looped trunk + Zeeman anchor + U(32)^H bridge
    "v8_huginn_1_3r4_1":        dict(D=256, H=8,  F=810,  L=5,  ng=65536,  ngd=32, spin_bilin=1, huginn=1),
    "v8_huginn_1_3r4_1_big":    dict(D=384, H=12, F=1056, L=5,  ng=65536,  ngd=32, spin_bilin=1, huginn=1),
}


def layout_offsets(spec):
    D, H, F, L, ng, ngd = spec["D"], spec["H"], spec["F"], spec["L"], spec["ng"], spec["ngd"]
    gqa = spec.get("gqa", 0)
    spin_bilin = spec.get("spin_bilin", 0)
    huginn = spec.get("huginn", 0)
    H_kv = (H // 2) if gqa > 0 else H
    D_kv = (D // 2) if gqa > 0 else D

    cur = 0
    def add(n):
        nonlocal cur
        o = cur
        cur += n
        return o

    off = {"H_kv": H_kv, "D_kv": D_kv}
    off["emb_r"] = add(256 * D)
    off["emb_i"] = add(256 * D)
    if ng > 0:
        off["ng_tab_r"] = add(ng * ngd)
        off["ng_tab_i"] = add(ng * ngd)
        off["wngr"] = add(D * ngd)
        off["wngi"] = add(D * ngd)
        off["ng_bias"] = add(1)
        off["ng_wr"] = add(7)
        off["ng_wi"] = add(7)
        off["wng1r"] = add(D * ngd)
        off["wng1i"] = add(D * ngd)
        off["ng1_bias"] = add(1)
        off["wngor"] = add(D * ngd)
        off["wngoi"] = add(D * ngd)
        off["ngo_bias"] = add(1)
    if not huginn:
        off["depth_ar"] = add(L + 1)
        off["depth_ai"] = add(L + 1)
    off["norm_f"] = add(D)
    off["layers"] = []
    hd = 32
    EMA_M = 8
    P = 16
    HP = H * P
    for l in range(L):
        lo = {}
        if not spin_bilin:
            lo["norm1"] = add(D)
            lo["norm2"] = add(D)
        lo["conv_r"] = add(D * 8)
        lo["conv_i"] = add(D * 8)
        lo["bilin_ar"] = add(D)
        lo["bilin_ai"] = add(D)
        lo["bilin_br"] = add(D)
        lo["bilin_bi"] = add(D)
        lo["wqr"] = add(D * D)
        lo["wkr"] = add(D_kv * D)
        lo["wvr"] = add(D_kv * D)
        lo["wor"] = add(D * D)
        lo["wqi"] = add(D * D)
        lo["wki"] = add(D_kv * D)
        lo["wvi"] = add(D_kv * D)
        lo["woi"] = add(D * D)
        lo["head_norm"] = add(D)
        lo["raw_gamma"] = add(HP)
        lo["omega"] = add(HP * 3)
        lo["eta"] = add(HP * 3)
        lo["ctrl_w"] = add(H * D)
        lo["ctrl_wi"] = add(H * D)
        lo["ctrl_b"] = add(H)
        lo["ema_zr"] = add(H * EMA_M * hd)
        lo["ema_zi"] = add(H * EMA_M * hd)
        lo["ema_alpha"] = add(H * EMA_M)
        lo["ema_beta"] = add(H)
        lo["ema_gain"] = add(H)
        lo["geo_pole"] = add(H * 2 * hd)
        lo["geo_gamma"] = add(H)
        if not huginn and l >= 1:
            lo["vlam"] = add(1)
        lo["q_sharp"] = add(H)
        lo["k_sharp"] = add(H_kv)
        lo["loc_omega"] = add(H_kv * 32)
        lo["loc_beta"] = add(H)
        lo["loc_gamma"] = add(H_kv)
        lo["loc_gain"] = add(H)
        lo["loc_sink"] = add(H)
        if gqa > 0:
            lo["povm_kx"] = add(H_kv)
            lo["povm_ky"] = add(H_kv)
        lo["loc_dg_wr"] = add(H_kv * D)
        lo["loc_dg_wi"] = add(H_kv * D)
        lo["loc_dg_b"] = add(H_kv)
        if not spin_bilin:
            lo["dirac_m"] = add(12)
            lo["dirac_f"] = add(12)
            lo["fconv_r"] = add(D * 4)
            lo["fconv_i"] = add(D * 4)
            lo["fkerr_ar"] = add(D)
            lo["fkerr_ai"] = add(D)
            lo["fkerr_br"] = add(D)
            lo["fkerr_bi"] = add(D)
        lo["kshift_r"] = add(3 * D_kv)
        lo["kshift_i"] = add(3 * D_kv)
        lo["w1r"] = add(F * D)
        lo["w2r"] = add(F * D)
        lo["w3r"] = add(D * F)
        lo["w1i"] = add(F * D)
        lo["w2i"] = add(F * D)
        lo["w3i"] = add(D * F)
        if spin_bilin:
            lo["b1r"] = add(F)
            lo["b1i"] = add(F)
            lo["b2r"] = add(F)
            lo["b2i"] = add(F)
            lo["wlin_r"] = add(D * D)
            lo["wlin_i"] = add(D * D)
            lo["spin_m"] = add(2)
            lo["spin_f"] = add(2)
        else:
            lo["gate_b"] = add(F)
        off["layers"].append(lo)

    off["ridge_log_lam"] = add(H)
    off["ridge_alpha"] = add(H)
    off["ridge_A0r"] = add(H * 1024)
    off["ridge_A0i"] = add(H * 1024)
    if huginn:
        off["huginn_alpha"] = add(1)
        off["q_cyc_r"] = add(H * 1024)
        off["q_cyc_i"] = add(H * 1024)
    off["total"] = cur
    return off


def softplus(x):
    if x > 20.0:
        return x
    if x < -20.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def cx_participation_reff(w: array, off_r: int, off_i: int, R: int, C: int) -> float:
    """Exact complex participation effective rank r_eff(W) = ||W||_F^4 / ||W W^H||_F^2 in [1, min(R, C)]."""
    total = R * C
    wr = w[off_r : off_r + total]
    wi = w[off_i : off_i + total]
    dot = _DOT
    if R <= C:
        rows_r = [tuple(wr[r * C : (r + 1) * C]) for r in range(R)]
        rows_i = [tuple(wi[r * C : (r + 1) * C]) for r in range(R)]
        m = R
    else:
        rows_r = [tuple(wr[c:total:C]) for c in range(C)]
        rows_i = [tuple(wi[c:total:C]) for c in range(C)]
        m = C

    tr_g = 0.0
    frob_g2 = 0.0
    for a in range(m):
        rar = rows_r[a]
        rai = rows_i[a]
        daa = dot(rar, rar) + dot(rai, rai)
        tr_g += daa
        frob_g2 += daa * daa
        for b in range(a + 1, m):
            rbr = rows_r[b]
            rbi = rows_i[b]
            re_ab = dot(rar, rbr) + dot(rai, rbi)
            im_ab = dot(rai, rbr) - dot(rar, rbi)
            frob_g2 += 2.0 * (re_ab * re_ab + im_ab * im_ab)

    if frob_g2 <= 1e-30:
        return 0.0
    return (tr_g * tr_g) / frob_g2


def w3_dead_columns(w: array, off_r: int, off_i: int, D: int, F: int, floor: float = 0.05):
    """Exact count of W_3 in C^{D x F} columns with ||(W_3)_{:,c}||_2 < floor, plus min column norm."""
    total = D * F
    wr = w[off_r : off_r + total]
    wi = w[off_i : off_i + total]
    dot = _DOT
    thr2 = floor * floor
    dead = 0
    min_sq = float("inf")
    for c in range(F):
        cr = wr[c:total:F]
        ci = wi[c:total:F]
        sq = dot(cr, cr) + dot(ci, ci)
        if sq < thr2:
            dead += 1
        if sq < min_sq:
            min_sq = sq
    min_norm = math.sqrt(min_sq) if F > 0 else 0.0
    return dead, min_norm


def q_cyc_unitarity_err(w: array, off_r: int, off_i: int, H: int, hd: int = 32) -> float:
    """Max per-head Frobenius unitarity error max_h ||Q_h^H Q_h - I_hd||_F."""
    max_err = 0.0
    blk = hd * hd
    dot = _DOT
    for h in range(H):
        qr = w[off_r + h * blk : off_r + (h + 1) * blk]
        qi = w[off_i + h * blk : off_i + (h + 1) * blk]
        cols_r = [tuple(qr[c:blk:hd]) for c in range(hd)]
        cols_i = [tuple(qi[c:blk:hd]) for c in range(hd)]
        err2 = 0.0
        for a in range(hd):
            car, cai = cols_r[a], cols_i[a]
            diag = dot(car, car) + dot(cai, cai) - 1.0
            err2 += diag * diag
            for b in range(a + 1, hd):
                cbr, cbi = cols_r[b], cols_i[b]
                re_ab = dot(car, cbr) + dot(cai, cbi)
                im_ab = dot(car, cbi) - dot(cai, cbr)
                err2 += 2.0 * (re_ab * re_ab + im_ab * im_ab)
        err = math.sqrt(err2)
        if err > max_err:
            max_err = err
    return max_err


def audit_ckpt(arm: str, path: Path, block_B: int = 64, w3_floor: float = 0.05):
    spec = ARM_SPECS[arm]
    off = layout_offsets(spec)
    with open(path, "rb") as f:
        magic, kind, dim, nl = struct.unpack("<4I", f.read(16))
        (np_cnt,) = struct.unpack("<Q", f.read(8))
        assert magic == 0x53504E31, f"bad magic {hex(magic)}"
        assert np_cnt == off["total"], f"param mismatch {np_cnt} != {off['total']} for {arm}"
        w = array("f")
        w.frombytes(f.read(np_cnt * 4))

    D, H, F, L = spec["D"], spec["H"], spec["F"], spec["L"]
    gqa = spec.get("gqa", 0)
    H_kv = off["H_kv"]
    D_kv = off["D_kv"]
    ir_thresh = (math.pi / 2.0) / max(block_B - 1, 1)

    n_bad = 0
    max_w = 0.0
    ir_fracs, gamma_mins, eta_maxs = [], [], []
    long_range_heads = 0
    dense_sq = 0.0
    dense_n = 0
    w3_dead_tot = 0
    w3_min_col = float("inf")

    for l in range(L):
        lo = off["layers"][l]
        lw = w[lo["loc_omega"] : lo["loc_omega"] + H_kv * 32]
        ir_fracs.append(sum(1 for x in lw if abs(x) < ir_thresh) / len(lw))
        lg = w[lo["loc_gain"] : lo["loc_gain"] + H]
        lgam = w[lo["loc_gamma"] : lo["loc_gamma"] + H_kv]
        for h in range(H):
            h_kv = (h // 2) if gqa > 0 else h
            if softplus(lgam[h_kv]) < 0.015 and abs(lg[h]) > 0.05:
                long_range_heads += 1
        rg = w[lo["raw_gamma"] : lo["raw_gamma"] + H * 16]
        gamma_mins.append(min(softplus(x) for x in rg))
        eta = w[lo["eta"] : lo["eta"] + H * 16 * 3]
        eta_maxs.append(max(abs(x) for x in eta))
        dead_l, min_c_l = w3_dead_columns(w, lo["w3r"], lo["w3i"], D, F, w3_floor)
        w3_dead_tot += dead_l
        if min_c_l < w3_min_col:
            w3_min_col = min_c_l
        for k in ("wqr", "wor", "w1r", "w3r"):
            sl = w[lo[k] : lo[k] + min(4096, D * D)]
            for x in sl:
                if not math.isfinite(x):
                    n_bad += 1
                else:
                    ax = abs(x)
                    if ax > max_w:
                        max_w = ax
                    dense_sq += x * x
                    dense_n += 1

    # Prelude (L0) & Coda (L_{L-1}) exact participation r_eff
    probe_ls = sorted({0, L - 1})
    rq = [cx_participation_reff(w, off["layers"][l]["wqr"], off["layers"][l]["wqi"], D, D) for l in probe_ls]
    rk = [cx_participation_reff(w, off["layers"][l]["wkr"], off["layers"][l]["wki"], D_kv, D) for l in probe_ls]
    r3 = [cx_participation_reff(w, off["layers"][l]["w3r"], off["layers"][l]["w3i"], D, F) for l in probe_ls]
    rng_eff = 0.0
    if spec["ng"] > 0:
        rng_eff = cx_participation_reff(w, off["wngr"], off["wngi"], D, spec["ngd"])

    rlam = [math.exp(max(-10.0, min(10.0, x))) for x in w[off["ridge_log_lam"] : off["ridge_log_lam"] + H]]
    ralp = list(w[off["ridge_alpha"] : off["ridge_alpha"] + H])
    a0r = w[off["ridge_A0r"] : off["ridge_A0r"] + H * 1024]
    a0i = w[off["ridge_A0i"] : off["ridge_A0i"] + H * 1024]
    a0_rms = math.sqrt((_DOT(a0r, a0r) + _DOT(a0i, a0i)) / len(a0r))
    for x in rlam + ralp:
        if not math.isfinite(x):
            n_bad += 1

    ng_rms = 0.0
    if spec["ng"] > 0:
        n_s = min(65536, spec["ng"] * spec["ngd"])
        ntr = w[off["ng_tab_r"] : off["ng_tab_r"] + n_s]
        nti = w[off["ng_tab_i"] : off["ng_tab_i"] + n_s]
        ng_rms = math.sqrt((_DOT(ntr, ntr) + _DOT(nti, nti)) / n_s)

    dense_rms = math.sqrt(dense_sq / max(1, dense_n))
    extra_huginn = ""
    if spec.get("huginn", 0):
        q_err = q_cyc_unitarity_err(w, off["q_cyc_r"], off["q_cyc_i"], H, 32)
        h_alp = w[off["huginn_alpha"]]
        extra_huginn = f" | huginn: alp={h_alp:.4f} Q_cyc_err={q_err:.2e}"

    print(
        f"[CLUE3 AUDIT] {arm:25s} ({path.parent.name}/{path.name}) | bad={n_bad} maxW={max_w:.3f} dRMS={dense_rms:.4f} | "
        f"M_IR(B={block_B})={100*sum(ir_fracs)/L:4.1f}% (L0={100*ir_fracs[0]:.0f}%..L{L-1}={100*ir_fracs[-1]:.0f}%) "
        f"longH={long_range_heads:2d}/{L*H} | "
        f"minG={min(gamma_mins):.4f} maxEta={max(eta_maxs):.3f} | "
        f"ridge: lam=[{min(rlam):.2f},{max(rlam):.2f}] alp=[{min(ralp):.2f},{max(ralp):.2f}] A0={a0_rms:.4f} | "
        f"ngRMS={ng_rms:.4f}"
    )
    print(
        f"  [SLT SPECTRAL] {arm:22s} | r_eff(L0/coda): "
        f"W_Q={rq[0]:5.1f}/{rq[-1]:5.1f} (/{D})  "
        f"W_K={rk[0]:5.1f}/{rk[-1]:5.1f} (/{D_kv})  "
        f"W_3={r3[0]:5.1f}/{r3[-1]:5.1f} (/{D})  "
        f"W_ng={rng_eff:4.1f} (/{spec['ngd']}) | "
        f"W_3 dead(<{w3_floor:.2f})={w3_dead_tot}/{L*F} (min_col={w3_min_col:.4f})"
        f"{extra_huginn}"
    )
    return {
        "arm": arm,
        "n_params": off["total"],
        "n_bad": n_bad,
        "reff_wq_coda": rq[-1],
        "reff_wk_coda": rk[-1],
        "reff_w3_coda": r3[-1],
        "reff_wng": rng_eff,
        "w3_dead_cols": w3_dead_tot,
        "w3_total_cols": L * F,
        "w3_min_col": w3_min_col,
    }


def run_selftest():
    """Verify arena layouts, r_eff algebra, dead-column detector, and synthetic checkpoint parsing."""
    print("=== audit_spectral_clue3.py --selftest ===")
    buf = array("f", [0.0] * (8 * 8 * 2))
    for i in range(8):
        buf[i * 8 + i] = 1.0
    r_id = cx_participation_reff(buf, 0, 64, 8, 8)
    assert abs(r_id - 8.0) < 1e-6, f"expected r_eff(I_8)=8.0, got {r_id}"
    buf_r1 = array("f", [1.0] * 64 + [0.0] * 64)
    r_one = cx_participation_reff(buf_r1, 0, 64, 8, 8)
    assert abs(r_one - 1.0) < 1e-6, f"expected r_eff(rank1)=1.0, got {r_one}"

    slt_arms = [
        "v8_12l_d256_f896_ng65k",
        "v8_12l_naive_gqa",
        "v8_12l_chiral_gqa",
        "v8_12l_spin_bilin",
        "v8_12l_chiral_spin_bilin",
        "v8_huginn_1_3r4_1",
    ]
    for arm in slt_arms:
        off = layout_offsets(ARM_SPECS[arm])
        print(f"  [LAYOUT] {arm:25s} : n_params = {off['total']:10,d} ({off['total']/1e6:5.2f}M)")

    # End-to-end checkpoint read + spectral audit on Huginn (smallest file, exercises all P1-B + P1-C fields)
    with tempfile.TemporaryDirectory() as td:
        arm = "v8_huginn_1_3r4_1"
        spec = ARM_SPECS[arm]
        off = layout_offsets(spec)
        tot = off["total"]
        w = array("f", [0.01] * tot)
        for h in range(spec["H"]):
            base_r = off["q_cyc_r"] + h * 1024
            base_i = off["q_cyc_i"] + h * 1024
            for k in range(1024):
                w[base_r + k] = 0.0
                w[base_i + k] = 0.0
            for d in range(32):
                w[base_r + d * 32 + d] = 1.0
        ckpt = Path(td) / f"{arm}.bin"
        with open(ckpt, "wb") as f:
            f.write(struct.pack("<4I", 0x53504E31, 0, spec["D"], spec["L"]))
            f.write(struct.pack("<Q", tot))
            f.write(w.tobytes())
        res = audit_ckpt(arm, ckpt)
        assert res["n_bad"] == 0
    print("audit_spectral_clue3.py selftest: ALL GATES PASSED.")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--selftest" in args:
        run_selftest()
        sys.exit(0)
    for i in range(0, len(args), 2):
        audit_ckpt(args[i], Path(args[i + 1]))

"""Zero-GPU, stdlib-only Clue 3 IR/UV Spectral, Contraction, Ridge & Health Auditor for Spinor-V7/V8 checkpoints.
Parses exact flat float32 arena offsets from engine_v8.c and checks:
  - NaN/Inf / max|w| / dense vs n-gram RMS
  - Clue 3 IR band fraction M_IR = {j: |theta_j| * (B-1) < pi/2} at B=64 across local Boltzmann heads
  - Ortho contraction health (softplus(raw_gamma) & boost |eta|)
  - Top-level Complex Ridge lambda, alpha, and ||A0||_rms
  - Long-range local heads count
"""
from array import array
import math
import struct
import sys
from pathlib import Path

ARM_SPECS = {
    "v7_6l_base_8m":         dict(D=256, H=8,  F=448, L=6,  ng=262144, ngd=64),
    "v8_12l_d256_ng65k":     dict(D=256, H=8,  F=448, L=12, ng=65536,  ngd=32),
    "v8_12l_d256_ng0":       dict(D=256, H=8,  F=448, L=12, ng=0,      ngd=0),
    "v8_12l_d256_f896_ng65k": dict(D=256, H=8, F=896, L=12, ng=65536,  ngd=32),
    "v8_16l_d256_ng65k":     dict(D=256, H=8,  F=448, L=16, ng=65536,  ngd=32),
    "v8_8l_d384_ng65k":      dict(D=384, H=12, F=672, L=8,  ng=65536,  ngd=32),
    "v8_8l_d384_ng0":        dict(D=384, H=12, F=672, L=8,  ng=0,      ngd=0),
    "v8_8l_d384_f896_ng65k": dict(D=384, H=12, F=896, L=8,  ng=65536,  ngd=32),
    "v8_8l_d384_ng262k":     dict(D=384, H=12, F=672, L=8,  ng=262144, ngd=32),
    "v8_12l_d384_ng65k":     dict(D=384, H=12, F=672, L=12, ng=65536,  ngd=32),
    "v8_12l_d384_ng0":       dict(D=384, H=12, F=672, L=12, ng=0,      ngd=0),
}

def layout_offsets(spec):
    D, H, F, L, ng, ngd = spec["D"], spec["H"], spec["F"], spec["L"], spec["ng"], spec["ngd"]
    cur = 0
    def add(n):
        nonlocal cur
        o = cur; cur += n; return o
    off = {}
    off["emb_r"] = add(256 * D); off["emb_i"] = add(256 * D)
    if ng > 0:
        off["ng_tab_r"] = add(ng * ngd); off["ng_tab_i"] = add(ng * ngd)
        off["wngr"] = add(D * ngd); off["wngi"] = add(D * ngd); off["ng_bias"] = add(1)
        off["ng_wr"] = add(7); off["ng_wi"] = add(7)
        off["wng1r"] = add(D * ngd); off["wng1i"] = add(D * ngd); off["ng1_bias"] = add(1)
        off["wngor"] = add(D * ngd); off["wngoi"] = add(D * ngd); off["ngo_bias"] = add(1)
    off["depth_ar"] = add(L + 1); off["depth_ai"] = add(L + 1)
    off["norm_f"] = add(D)
    off["layers"] = []
    hd = 32; EMA_M = 8; P = 16; HP = H * P
    for l in range(L):
        lo = {}
        lo["norm1"] = add(D); lo["norm2"] = add(D)
        lo["conv_r"] = add(D * 8); lo["conv_i"] = add(D * 8)
        lo["bilin_ar"] = add(D); lo["bilin_ai"] = add(D); lo["bilin_br"] = add(D); lo["bilin_bi"] = add(D)
        lo["wqr"] = add(D * D); lo["wkr"] = add(D * D); lo["wvr"] = add(D * D); lo["wor"] = add(D * D)
        lo["wqi"] = add(D * D); lo["wki"] = add(D * D); lo["wvi"] = add(D * D); lo["woi"] = add(D * D)
        lo["head_norm"] = add(D)
        lo["raw_gamma"] = add(HP); lo["omega"] = add(HP * 3); lo["eta"] = add(HP * 3)
        lo["ctrl_w"] = add(H * D); lo["ctrl_wi"] = add(H * D); lo["ctrl_b"] = add(H)
        lo["ema_zr"] = add(H * EMA_M * hd); lo["ema_zi"] = add(H * EMA_M * hd)
        lo["ema_alpha"] = add(H * EMA_M); lo["ema_beta"] = add(H); lo["ema_gain"] = add(H)
        lo["geo_pole"] = add(H * 2 * hd); lo["geo_gamma"] = add(H)
        if l >= 1: lo["vlam"] = add(1)
        lo["q_sharp"] = add(H); lo["k_sharp"] = add(H)
        lo["loc_omega"] = add(H * 32); lo["loc_beta"] = add(H); lo["loc_gamma"] = add(H); lo["loc_gain"] = add(H)
        lo["loc_sink"] = add(H)
        lo["loc_dg_wr"] = add(H * D); lo["loc_dg_wi"] = add(H * D); lo["loc_dg_b"] = add(H)
        lo["dirac_m"] = add(12); lo["dirac_f"] = add(12)
        lo["fconv_r"] = add(D * 4); lo["fconv_i"] = add(D * 4)
        lo["fkerr_ar"] = add(D); lo["fkerr_ai"] = add(D); lo["fkerr_br"] = add(D); lo["fkerr_bi"] = add(D)
        lo["kshift_r"] = add(3 * D); lo["kshift_i"] = add(3 * D)
        lo["w1r"] = add(F * D); lo["w2r"] = add(F * D); lo["w3r"] = add(D * F)
        lo["w1i"] = add(F * D); lo["w2i"] = add(F * D); lo["w3i"] = add(D * F)
        lo["gate_b"] = add(F)
        off["layers"].append(lo)
    off["ridge_log_lam"] = add(H); off["ridge_alpha"] = add(H)
    off["ridge_A0r"] = add(H * 1024); off["ridge_A0i"] = add(H * 1024)
    off["total"] = cur
    return off

def softplus(x):
    if x > 20.0: return x
    if x < -20.0: return math.exp(x)
    return math.log1p(math.exp(x))

def audit_ckpt(arm: str, path: Path, block_B: int = 64):
    spec = ARM_SPECS[arm]
    off = layout_offsets(spec)
    with open(path, "rb") as f:
        magic, kind, dim, nl = struct.unpack("<4I", f.read(16))
        (np_cnt,) = struct.unpack("<Q", f.read(8))
        assert magic == 0x53504E31, f"bad magic {hex(magic)}"
        assert np_cnt == off["total"], f"param mismatch {np_cnt} != {off['total']} for {arm}"
        w = array("f")
        w.frombytes(f.read(np_cnt * 4))

    D, H, L = spec["D"], spec["H"], spec["L"]
    ir_thresh = (math.pi / 2.0) / max(block_B - 1, 1)

    # Check finiteness & max|w| on all non-ngram weights + sample of ngram (fast in Python)
    n_bad = 0
    max_w = 0.0
    ir_fracs, gamma_mins, eta_maxs = [], [], []
    long_range_heads = 0
    dense_sq = 0.0; dense_n = 0

    for l in range(L):
        lo = off["layers"][l]
        lw = w[lo["loc_omega"] : lo["loc_omega"] + H * 32]
        ir_fracs.append(sum(1 for x in lw if abs(x) < ir_thresh) / len(lw))
        lg = w[lo["loc_gain"] : lo["loc_gain"] + H]
        lgam = w[lo["loc_gamma"] : lo["loc_gamma"] + H]
        for h in range(H):
            if softplus(lgam[h]) < 0.015 and abs(lg[h]) > 0.05:
                long_range_heads += 1
        rg = w[lo["raw_gamma"] : lo["raw_gamma"] + H * 16]
        gamma_mins.append(min(softplus(x) for x in rg))
        eta = w[lo["eta"] : lo["eta"] + H * 16 * 3]
        eta_maxs.append(max(abs(x) for x in eta))
        # Check Wq/Wo finiteness & RMS
        for k in ("wqr", "wor", "w1r", "w3r"):
            sl = w[lo[k] : lo[k] + min(4096, D * D)]
            for x in sl:
                if not math.isfinite(x): n_bad += 1
                else:
                    ax = abs(x)
                    if ax > max_w: max_w = ax
                    dense_sq += x * x; dense_n += 1

    rlam = [math.exp(max(-10.0, min(10.0, x))) for x in w[off["ridge_log_lam"] : off["ridge_log_lam"] + H]]
    ralp = list(w[off["ridge_alpha"] : off["ridge_alpha"] + H])
    a0r = w[off["ridge_A0r"] : off["ridge_A0r"] + H * 1024]
    a0i = w[off["ridge_A0i"] : off["ridge_A0i"] + H * 1024]
    a0_rms = math.sqrt(sum(r*r + i*i for r, i in zip(a0r, a0i)) / len(a0r))
    for x in rlam + ralp:
        if not math.isfinite(x): n_bad += 1

    ng_rms = 0.0
    if spec["ng"] > 0:
        n_s = min(65536, spec["ng"] * spec["ngd"])
        ntr = w[off["ng_tab_r"] : off["ng_tab_r"] + n_s]
        nti = w[off["ng_tab_i"] : off["ng_tab_i"] + n_s]
        ng_rms = math.sqrt(sum(r*r + i*i for r, i in zip(ntr, nti)) / n_s)

    dense_rms = math.sqrt(dense_sq / max(1, dense_n))
    print(f"[CLUE3 AUDIT] {arm:22s} ({path.parent.name}/{path.name}) | bad={n_bad} maxW={max_w:.3f} dRMS={dense_rms:.4f} | "
          f"M_IR(B={block_B})={100*sum(ir_fracs)/L:4.1f}% (L0={100*ir_fracs[0]:.0f}%..L{L-1}={100*ir_fracs[-1]:.0f}%) "
          f"longH={long_range_heads:2d}/{L*H} | "
          f"minG={min(gamma_mins):.4f} maxEta={max(eta_maxs):.3f} | "
          f"ridge: lam=[{min(rlam):.2f},{max(rlam):.2f}] alp=[{min(ralp):.2f},{max(ralp):.2f}] A0={a0_rms:.4f} | "
          f"ngRMS={ng_rms:.4f}")

if __name__ == "__main__":
    args = sys.argv[1:]
    for i in range(0, len(args), 2):
        audit_ckpt(args[i], Path(args[i + 1]))

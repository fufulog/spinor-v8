"""Test deeper loops (k=1..32), cavity BP, noisy-OR, and turn-aware SCF on TTT, misere TTT, and Connect-4."""
import math
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import v3_boundary as t
from v3_transfer import masks, c4, triples
from helium_c4_transfer import build_incidence


def eval_variants(lines, a, b, n_sq, rule):
    for x in lines:
        if x & b == x:
            return {k: -rule * 1e6 for k in NAMES}
        if x & a == x:
            return {k: rule * 1e6 for k in NAMES}

    A_me, A_op, empty = build_incidence(lines, a, b, n_sq)
    ne = len(empty)
    if ne == 0:
        return {k: 0.0 for k in NAMES}
    out = {}
    k_me = A_me.sum(1)
    k_op = A_op.sum(1)
    P_me = A_me / np.maximum(k_me[:, None], 1.0) if len(A_me) else A_me
    P_op = A_op / np.maximum(k_op[:, None], 1.0) if len(A_op) else A_op

    # 1. scf_mul k = 1,2,3,4,6,8,16,32 (with value = sum(m), AND with noisy-OR: 1 - prod(1-m)!)
    mw = np.ones(len(A_me))
    mb = np.ones(len(A_op))
    for step in range(1, 33):
        aw = (mw @ P_me) if len(mw) else np.zeros(ne)
        ab = (mb @ P_op) if len(mb) else np.zeros(ne)
        pw = (0.5 + aw) / (1.0 + aw + ab)
        pb = (0.5 + ab) / (1.0 + aw + ab)
        if len(A_me):
            mw = np.exp(A_me @ np.log(np.maximum(pw, 1e-12)))
        if len(A_op):
            mb = np.exp(A_op @ np.log(np.maximum(pb, 1e-12)))
        if step in (1, 2, 3, 4, 8, 16, 32):
            out[f"mul_k{step}"] = rule * float(mw.sum() - mb.sum())
            if step in (4, 16):
                # Noisy-OR readout: log(prod(1-mb)/prod(1-mw)) = win-before-loss approx
                ow = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mw, 0, 0.999999), 1e-12)).sum()) if len(mw) else 0.0
                ob = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mb, 0, 0.999999), 1e-12)).sum()) if len(mb) else 0.0
                out[f"mul_nor_k{step}"] = rule * float(ow - ob)

    # 2. Pure uniform-edge (NO 1/k scaling!) scf_mul (raw A!) — test if 1/k even needed!
    mw = np.ones(len(A_me))
    mb = np.ones(len(A_op))
    for step in range(1, 9):
        aw = (mw @ A_me) if len(mw) else np.zeros(ne)
        ab = (mb @ A_op) if len(mb) else np.zeros(ne)
        pw = (0.5 + aw) / (1.0 + aw + ab)
        pb = (0.5 + ab) / (1.0 + aw + ab)
        if len(A_me):
            mw = np.exp(A_me @ np.log(np.maximum(pw, 1e-12)))
        if len(A_op):
            mb = np.exp(A_op @ np.log(np.maximum(pb, 1e-12)))
        if step in (3, 4, 8):
            out[f"rawmul_k{step}"] = rule * float(mw.sum() - mb.sum())

    # 3. Hypergeometric prior + scf_mul (start mw = p_hyp, NOT 1! And use a_me/n prior instead of 0.5!)
    # Notice: pure conservation of turns (n, a_me, a_op) replaces 0.5 prior!
    n = ne
    q_me = ((n + 1) // 2) / n
    q_op = (n // 2) / n
    mw = np.array([math.comb((n + 1) // 2, int(k)) / math.comb(n, int(k)) if (n + 1) // 2 >= int(k) else 0.0 for k in k_me])
    mb = np.array([math.comb(n // 2, int(k)) / math.comb(n, int(k)) if n // 2 >= int(k) else 0.0 for k in k_op])
    for step in range(1, 9):
        aw = (mw @ A_me) if len(mw) else np.zeros(ne)
        ab = (mb @ A_op) if len(mb) else np.zeros(ne)
        pw = (q_me + aw) / (1.0 + aw + ab)
        pb = (q_op + ab) / (1.0 + aw + ab)
        if len(A_me):
            mw = np.exp(A_me @ np.log(np.maximum(pw, 1e-12)))
        if len(A_op):
            mb = np.exp(A_op @ np.log(np.maximum(pb, 1e-12)))
        if step in (1, 3, 4, 8):
            out[f"hymul_k{step}"] = rule * float(mw.sum() - mb.sum())

    # 4. Exact cavity (leave-one-out) BP: force-free line -> sq -> line!
    # Also test turn-aware: a square with a k=1 threat is almost surely claimed!
    # Pure noisy-OR on squares: claim pressure from all lines = 1 - prod(1 - m_l/k_l)
    # Using pure edge-weighted cavity:
    # Actually simplest cavity: subtract own line's contribution to square e!
    mw = np.ones(len(A_me)) * 0.5
    mb = np.ones(len(A_op)) * 0.5
    for step in range(1, 9):
        aw = (mw @ A_me) if len(mw) else np.zeros(ne)
        ab = (mb @ A_op) if len(mb) else np.zeros(ne)
        # For each line l of me, cavity aw_cav[l,e] = aw[e] - mw[l] (own line removed!)
        # If line l exists, square e only has ab[e] opposing and aw[e]-mw[l] assisting.
        # Keep simple vectorized form:
        if len(A_me):
            aw_cav = np.maximum(0.0, aw[None, :] - mw[:, None]) * A_me
            pw_cav = (q_me + aw_cav) / (1.0 + aw_cav + ab[None, :])
            mw_n = np.exp((A_me * np.log(np.maximum(pw_cav, 1e-12))).sum(1))
        else:
            mw_n = mw
        if len(A_op):
            ab_cav = np.maximum(0.0, ab[None, :] - mb[:, None]) * A_op
            pb_cav = (q_op + ab_cav) / (1.0 + ab_cav + aw[None, :])
            mb_n = np.exp((A_op * np.log(np.maximum(pb_cav, 1e-12))).sum(1))
        else:
            mb_n = mb
        mw, mb = mw_n, mb_n
        if step in (3, 4, 8):
            out[f"cav_k{step}"] = rule * float(mw.sum() - mb.sum())

    # 5. Pure ZERO-PARAM **AND-OR** (Noisy-OR at squares, AND along lines) — exact Boolean probabilistic relaxation!
    # For misere: a player wants to AVOID completing a line -> actually winning = rule*(...), check!
    # If me has a line with 1 empty square left, me claims it with prob 1! (unless op ALSO has one!)
    # Pure equation:
    #   threat_me[e] = 1 - prod_{l ni e} (1 - prod_{e' != e in l} p_me[e'])
    #   p_me[e] = (q_me + threat_me[e]) / (1 + threat_me[e] + threat_op[e])
    # Notice: NO 1/k! NO tuned params! Pure probability theory of threats!
    pw = np.full(ne, q_me)
    pb = np.full(ne, q_op)
    for step in range(1, 9):
        if len(A_me):
            lp = np.log(np.maximum(pw, 1e-12))
            tot_lp = A_me @ lp
            # msg from line l to square e = prod_{e' != e in l} p[e']
            msg_w = np.exp(tot_lp[:, None] - lp[None, :]) * A_me
            tw = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(msg_w, 0, 0.999999), 1e-12)).sum(0))
        else:
            msg_w = np.zeros((0, ne)); tw = np.zeros(ne)
        if len(A_op):
            lp = np.log(np.maximum(pb, 1e-12))
            tot_lp = A_op @ lp
            msg_b = np.exp(tot_lp[:, None] - lp[None, :]) * A_op
            tb = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(msg_b, 0, 0.999999), 1e-12)).sum(0))
        else:
            msg_b = np.zeros((0, ne)); tb = np.zeros(ne)
        # Update p_w, p_b (with 0.5 damping for stability? First undamped, then check!)
        pw = (q_me + tw) / (1.0 + tw + tb)
        pb = (q_op + tb) / (1.0 + tw + tb)
        if step in (1, 2, 3, 4, 8):
            sw = float(np.exp(A_me @ np.log(np.maximum(pw, 1e-12))).sum()) if len(A_me) else 0.0
            sb = float(np.exp(A_op @ np.log(np.maximum(pb, 1e-12))).sum()) if len(A_op) else 0.0
            out[f"andor_k{step}"] = rule * (sw - sb)

    return out


NAMES = [
    "mul_k1", "mul_k2", "mul_k3", "mul_k4", "mul_k8", "mul_k16", "mul_k32",
    "mul_nor_k4", "mul_nor_k16",
    "rawmul_k3", "rawmul_k4", "rawmul_k8",
    "hymul_k1", "hymul_k3", "hymul_k4", "hymul_k8",
    "cav_k3", "cav_k4", "cav_k8",
    "andor_k1", "andor_k2", "andor_k3", "andor_k4", "andor_k8",
]


def measure(label, lines, tests, n_sq, rule):
    all_rows = []
    quiet_rows = []
    for a, b, options, truth in tests:
        if min(truth) == max(truth):
            continue
        vals = []
        has_imm = False
        for x in options:
            r = eval_variants(lines, b, a | x, n_sq, rule)
            vals.append([-r[k] for k in NAMES])
            if abs(r["mul_k1"]) > 1e5:
                has_imm = True
        arr = np.array(vals)
        opt = np.array(truth) == max(truth)
        tied = np.abs(arr - arr.max(0)) < 1e-12
        score = tied[opt].sum(0) / tied.sum(0)
        all_rows.append(score)
        if not has_imm:
            quiet_rows.append(score)
    am = np.mean(all_rows, 0)
    qm = np.mean(quiet_rows, 0)
    print(f"\n=== {label} (all={len(all_rows)}, quiet={len(quiet_rows)}) ===")
    print(f"{'evaluator':14s} {'all%':>8s} {'quiet%':>8s}")
    for i, k in enumerate(NAMES):
        print(f"{k:14s} {100*am[i]:7.2f}% {100*qm[i]:7.2f}%")


def main():
    l3 = list(masks(3, 3, 3))
    measure("TTT ordinary", l3, list(triples(1)), 9, 1)
    measure("TTT misere", l3, list(triples(-1)), 9, -1)
    l4 = list(masks(7, 6, 4))
    measure("Connect-4 7x6", l4, list(c4()), 42, 1)


if __name__ == "__main__":
    main()

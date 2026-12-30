"""Test Hodge-Dirac, Yukawa/resolvent, wave, Minkowski, Perron/Bohm, and circuit operators
on TTT, misere TTT, and Connect-4 7x6 (exact ground truth). Zero parameters, game-agnostic."""
import math
import pathlib
import sys
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import v3_boundary as t
from v3_transfer import masks, c4, triples
from helium_c4_transfer import build_incidence


NAMES = [
    "mul_k8", "mul_nor_k4", "mul_nor_k8",
    "dirac_res_raw", "dirac_res_P",
    "dirac_res_signed_P", "dirac_wave_t1", "dirac_wave_t2",
    "yukawa_L0_P", "yukawa_L0_raw",
    "heat_L0_P", "perron_eig_raw", "perron_eig_P",
    "harmonic_bvp", "dirac_mink_res",
    "sp_or_k1", "sp_or_k2", "sp_or_k3", "sp_or_k4", "sp_or_k8",
    "clifford_11_k4", "clifford_11_k8",
    "res_inv_k_k4", "res_inv_k_k8",
]


def eval_ops(lines, a, b, n_sq, rule):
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
    k_me = A_me.sum(1) if len(A_me) else np.zeros(0)
    k_op = A_op.sum(1) if len(A_op) else np.zeros(0)
    P_me = A_me / np.maximum(k_me[:, None], 1.0) if len(A_me) else A_me
    P_op = A_op / np.maximum(k_op[:, None], 1.0) if len(A_op) else A_op

    # Baseline mul_k8 & mul_nor_k4/k8
    mw = np.ones(len(A_me))
    mb = np.ones(len(A_op))
    for step in range(1, 9):
        aw = (mw @ P_me) if len(mw) else np.zeros(ne)
        ab = (mb @ P_op) if len(mb) else np.zeros(ne)
        pw = (0.5 + aw) / (1.0 + aw + ab)
        pb = 1.0 - pw
        if len(A_me):
            mw = np.exp(A_me @ np.log(np.maximum(pw, 1e-12)))
        if len(A_op):
            mb = np.exp(A_op @ np.log(np.maximum(pb, 1e-12)))
        if step in (4, 8):
            ow = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mw, 0, 1 - 1e-12), 1e-12)).sum()) if len(mw) else 0.0
            ob = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mb, 0, 1 - 1e-12), 1e-12)).sum()) if len(mb) else 0.0
            out[f"mul_nor_k{step}"] = rule * float(ow - ob)
            if step == 8:
                out["mul_k8"] = rule * float(mw.sum() - mb.sum())

    # Hodge-Dirac resolvent: D = [[0, M^T], [M, 0]], solve (I + D) psi = [0; 1_lines]
    # Note: the empty-square component psi_0 = -(I + M^T M)^{-1} M^T 1; line component = (I + M M^T)^{-1} 1
    # Check sum of line resolvent values (pure screened Green's function!)
    def line_res(M):
        if len(M) == 0:
            return 0.0
        nL = len(M)
        G = np.eye(nL) + M @ M.T
        ones = np.ones(nL)
        return float(np.linalg.solve(G, ones).sum())

    out["dirac_res_raw"] = rule * (line_res(A_me) - line_res(A_op))
    out["dirac_res_P"] = rule * (line_res(P_me) - line_res(P_op))

    # Signed Hodge-Dirac: lines have charge +1 (me) and -1 (op) coupled via SHARED empty squares!
    # Wait: solve (I + M^T M) phi = M^T q where q = [+1_me; -1_op], then score = q^T M phi = ||...||
    # Actually compare sum of |phi| aligned with me vs op:
    # (I + P_me^T P_me + P_op^T P_op) phi = P_me^T 1 - P_op^T 1, then score = 1^T P_me phi - 1^T P_op phi?
    # Better: net line response = (I + M M^T)^{-1} q, read out sum(me) - sum(op) — wait:
    # M = [P_me; P_op], q = [+1; -1]. If a square is contested, +1 and -1 compete in M^T M!
    if len(A_me) + len(A_op) > 0:
        M = np.vstack([P_me, P_op]) if len(A_me) and len(A_op) else (P_me if len(A_me) else P_op)
        q = np.concatenate([np.ones(len(A_me)), -np.ones(len(A_op))])
        # Note: use square coupling S = I_ne + M^T M:
        # phi = S^{-1} (M^T q), line_val = q - M phi -> sum over me - sum over op
        phi = np.linalg.solve(np.eye(ne) + M.T @ M, M.T @ q)
        lv = q - M @ phi
        # wait: q^T lv = q^T (I + M M^T)^{-1} q is symmetric, so read out me vs op separately?
        # Wait! If we use q = [+1_me; +1_op] (total pressure), and compare P_me phi vs P_op phi, it cancels!
        # Instead, compute exact charge at lines when me lines are +1 source and op lines are -1 sink (harmonic BVP!):
        # For each empty square e: (d_me(e) + d_op(e)) phi(e) = d_me(e) - d_op(e) -> weighted by lines!
        d_me = (P_me.sum(0)) if len(A_me) else np.zeros(ne)
        d_op = (P_op.sum(0)) if len(A_op) else np.zeros(ne)
        phi_h = (d_me - d_op) / np.maximum(d_me + d_op, 1e-12)
        out["harmonic_bvp"] = rule * float(
            (P_me @ phi_h).sum() if len(P_me) else 0.0
            - ((P_op @ (-phi_h)).sum() if len(P_op) else 0.0)
        )
        # Signed Dirac: solve (I + D) [u; v] = [0; q] where v_me - v_op is symmetric; instead use
        # source on empty squares = 0, mass +1 on me lines, -1 on op lines (asymmetric mass!):
        # (M_line + D^2) -> check pure Yukawa L0: (I + M^T M)^{-1} for me vs op separately:
        out["dirac_res_signed_P"] = rule * float(
            (lv[:len(A_me)].sum() if len(A_me) else 0.0) + (lv[len(A_me):].sum() if len(A_op) else 0.0)
        )
        # Check Dirichlet wave / heat on L0 = M^T M:
        def wave_score(Mat, tt):
            if len(Mat) == 0:
                return 0.0
            # cos(t * sqrt(M M^T)) * 1 summed over lines (surviving amplitude!)
            s = np.linalg.svd(Mat, compute_uv=False)
            # wait: exact projection onto left singular vectors:
            U, sv, _ = np.linalg.svd(Mat, full_matrices=False)
            proj = U.T @ np.ones(len(Mat))
            return float((proj ** 2 * np.cos(tt * sv)).sum() + (len(Mat) - (proj ** 2).sum()))

        out["dirac_wave_t1"] = rule * (wave_score(P_me, 1.0) - wave_score(P_op, 1.0))
        out["dirac_wave_t2"] = rule * (wave_score(P_me, 2.0) - wave_score(P_op, 2.0))

        # Minkowski/mixed-signature Dirac resolvent:
        # Lines of me give +P_me^T P_me, op give -P_op^T P_op! Check trace(log(I + ...)) or eigh
        # Wait: use (I + L_me)^{-1} vs (I + L_op)^{-1} on empty squares (Yukawa L0!)
        def yuk(Mat):
            if len(Mat) == 0:
                return 0.0
            nL = len(Mat)
            # Total 1->0->1 susceptibility: 1^T (I + Mat Mat^T)^{-1} Mat Mat^T 1 = nL - 1^T (I+MM^T)^{-1} 1
            return float(nL - np.linalg.solve(np.eye(nL) + Mat @ Mat.T, np.ones(nL)).sum())
        out["yukawa_L0_P"] = rule * (yuk(P_me) - yuk(P_op))
        out["yukawa_L0_raw"] = rule * (yuk(A_me) - yuk(A_op))

        # Heat kernel on lines: 1^T exp(-M M^T) 1 (survival probability of lines under diffusion through empty squares!)
        def heat(Mat):
            if len(Mat) == 0:
                return 0.0
            U, sv, _ = np.linalg.svd(Mat, full_matrices=False)
            proj = U.T @ np.ones(len(Mat))
            return float((proj ** 2 * np.exp(-sv * sv)).sum() + (len(Mat) - (proj ** 2).sum()))
        out["heat_L0_P"] = rule * (heat(P_me) - heat(P_op))

        # Bohm/Perron ground state: largest singular value of Mat (growth rate of branching threats!)
        def perron(Mat):
            if len(Mat) == 0:
                return 0.0
            return float(np.linalg.svd(Mat, compute_uv=False)[0])
        out["perron_eig_raw"] = rule * (perron(A_me) - perron(A_op))
        out["perron_eig_P"] = rule * (perron(P_me) - perron(P_op))

        # Minkowski coupled operator on empty squares: phi = (I + P_me^T P_me - P_op^T P_op)?
        # Better: pure 2-side coupled Klein-Gordon / Minkowski matrix [[I, P_me^T, -P_op^T], [P_me, I, 0], [P_op, 0, I]]
        # Actually Schur complement gives (I - P_me^T P_me + P_op^T P_op); use damped mass=2:
        # Compare 1_me^T P_me (2 I + P_op^T P_op)^{-1} P_me^T 1_me vs swap! (screened by OPPONENT only!)
        def scr(M1, M2):
            if len(M1) == 0:
                return 0.0
            L2 = M2.T @ M2 if len(M2) else np.zeros((ne, ne))
            rhs = M1.sum(0)
            return float(rhs @ np.linalg.solve(np.eye(ne) + L2, rhs))
        out["dirac_mink_res"] = rule * (scr(P_me, P_op) - scr(P_op, P_me))
    else:
        for k in ["harmonic_bvp", "dirac_res_signed_P", "dirac_wave_t1", "dirac_wave_t2",
                  "yukawa_L0_P", "yukawa_L0_raw", "heat_L0_P", "perron_eig_raw", "perron_eig_P",
                  "dirac_mink_res"]:
            out[k] = 0.0

    # Pure Series-Parallel (AND along line, OR at square) with exact cavity leave-one-out
    pw = np.full(ne, 0.5)
    pb = np.full(ne, 0.5)
    for step in range(1, 9):
        # For each line l and empty sq e in l, completion prob given e is already taken = prod_{e'!=e} p[e']
        if len(A_me):
            lpw = np.log(np.maximum(pw, 1e-12))
            tot_w = A_me @ lpw
            # prob line completes if e is claimed:
            m_excl_w = np.exp(tot_w[:, None] - lpw[None, :]) * A_me
            tw = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(m_excl_w, 0, 1 - 1e-12), 1e-12)).sum(0))
        else:
            tw = np.zeros(ne)
        if len(A_op):
            lpb = np.log(np.maximum(pb, 1e-12))
            tot_b = A_op @ lpb
            m_excl_b = np.exp(tot_b[:, None] - lpb[None, :]) * A_op
            tb = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(m_excl_b, 0, 1 - 1e-12), 1e-12)).sum(0))
        else:
            tb = np.zeros(ne)
        pw = (0.5 + tw) / (1.0 + tw + tb)
        pb = (0.5 + tb) / (1.0 + tw + tb)
        if step in (1, 2, 3, 4, 8):
            mw2 = np.exp(A_me @ np.log(np.maximum(pw, 1e-12))) if len(A_me) else np.zeros(0)
            mb2 = np.exp(A_op @ np.log(np.maximum(pb, 1e-12))) if len(A_op) else np.zeros(0)
            ow = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mw2, 0, 1 - 1e-12), 1e-12)).sum()) if len(mw2) else 0.0
            ob = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mb2, 0, 1 - 1e-12), 1e-12)).sum()) if len(mb2) else 0.0
            out[f"sp_or_k{step}"] = rule * float(ow - ob)

    # Split-complex Cl(1,1) / hyperbolic rapidity update on lines <-> empty squares!
    # In light-front coords (K2!), line weight is rapidity r_l >= 0; empty sq has u_e = sum_{me} r_l - sum_{op} r_l (signed field!)
    # Then p_me(e) = sigmoid(u_e) = exp(u_e/2) / (exp(u_e/2)+exp(-u_e/2)) -> EXACT hyperbolic tangent!
    mw = np.ones(len(A_me))
    mb = np.ones(len(A_op))
    for step in range(1, 9):
        aw = (mw @ P_me) if len(mw) else np.zeros(ne)
        ab = (mb @ P_op) if len(mb) else np.zeros(ne)
        # Rapidity difference = field! No 0.5 prior! Pure e^{aw - ab} / (e^{aw-ab} + e^{ab-aw}) = sigmoid(2*(aw-ab))!
        diff = aw - ab
        pw = 1.0 / (1.0 + np.exp(-2.0 * np.clip(diff, -20, 20)))
        pb = 1.0 - pw
        if len(A_me):
            mw = np.exp(A_me @ np.log(np.maximum(pw, 1e-12)))
        if len(A_op):
            mb = np.exp(A_op @ np.log(np.maximum(pb, 1e-12)))
        if step in (4, 8):
            ow = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mw, 0, 1 - 1e-12), 1e-12)).sum()) if len(mw) else 0.0
            ob = 1.0 - np.exp(np.log(np.maximum(1.0 - np.clip(mb, 0, 1 - 1e-12), 1e-12)).sum()) if len(mb) else 0.0
            out[f"clifford_11_k{step}"] = rule * float(ow - ob)

    # Reciprocal-resistance version (analog of chess RSCF g = sum 1/R_l!):
    # Each line has resistance R_l = sum_{e in l} (1 - p_c(e))/p_c(e) = sum odds against!
    # Square conductance g_c(e) = sum_{l ni e} 1 / (R_l + 1), p_c(e) = (0.5 + g_c) / (1 + g_w + g_b)
    pw = np.full(ne, 0.5)
    pb = np.full(ne, 0.5)
    for step in range(1, 9):
        rw = (A_me @ ((1.0 - pw) / np.maximum(pw, 1e-9))) if len(A_me) else np.zeros(0)
        rb = (A_op @ ((1.0 - pb) / np.maximum(pb, 1e-9))) if len(A_op) else np.zeros(0)
        gw = ((1.0 / (1.0 + rw)) @ A_me) if len(A_me) else np.zeros(ne)
        gb = ((1.0 / (1.0 + rb)) @ A_op) if len(A_op) else np.zeros(ne)
        pw = (0.5 + gw) / (1.0 + gw + gb)
        pb = 1.0 - pw
        if step in (4, 8):
            ow = float((1.0 / (1.0 + rw)).sum()) if len(rw) else 0.0
            ob = float((1.0 / (1.0 + rb)).sum()) if len(rb) else 0.0
            out[f"res_inv_k_k{step}"] = rule * (ow - ob)

    return out


def measure(label, lines, tests, n_sq, rule):
    all_rows = []
    quiet_rows = []
    for a, b, options, truth in tests:
        if min(truth) == max(truth):
            continue
        vals = []
        has_imm = False
        for x in options:
            r = eval_ops(lines, b, a | x, n_sq, rule)
            vals.append([-r[k] for k in NAMES])
            if abs(r["mul_k8"]) > 1e5:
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
    print(f"{'evaluator':22s} {'all%':>8s} {'quiet%':>8s}")
    for i, k in enumerate(NAMES):
        print(f"{k:22s} {100*am[i]:7.2f}% {100*qm[i]:7.2f}%")


if __name__ == "__main__":
    l3 = list(masks(3, 3, 3))
    measure("TTT ordinary", l3, list(triples(1)), 9, 1)
    measure("TTT misere", l3, list(triples(-1)), 9, -1)
    l4 = list(masks(7, 6, 4))
    measure("Connect-4 7x6", l4, list(c4()), 42, 1)

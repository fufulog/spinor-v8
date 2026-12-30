"""Helium transfer test: test the EXACT same zero-parameter operators on TTT, misere TTT, and Connect-4."""
import math
import pathlib
import sys
import collections
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import v3_boundary as t
from v3_transfer import masks, c4, triples


def build_incidence(lines, a, b, n_sq):
    """Bipartite incidence A_me (active_lines x empty_sqs), A_op (active_lines x empty_sqs).
    Also returns remaining count k for each line (purely the row sum of A!)."""
    empty_mask = ((1 << n_sq) - 1) ^ (a | b)
    empty = [i for i in range(n_sq) if empty_mask & (1 << i)]
    if not empty:
        return np.zeros((0, 0)), np.zeros((0, 0)), empty
    sq_idx = {s: i for i, s in enumerate(empty)}
    rows_me = []
    rows_op = []
    for x in lines:
        rem = x & empty_mask
        if not (x & b):
            r = np.zeros(len(empty), dtype=np.float64)
            m = rem
            while m:
                lsb = m & -m
                r[sq_idx[lsb.bit_length() - 1]] = 1.0
                m ^= lsb
            rows_me.append(r)
        if not (x & a):
            r = np.zeros(len(empty), dtype=np.float64)
            m = rem
            while m:
                lsb = m & -m
                r[sq_idx[lsb.bit_length() - 1]] = 1.0
                m ^= lsb
            rows_op.append(r)
    A_me = np.array(rows_me, dtype=np.float64) if rows_me else np.zeros((0, len(empty)))
    A_op = np.array(rows_op, dtype=np.float64) if rows_op else np.zeros((0, len(empty)))
    return A_me, A_op, empty


def eval_all(lines, a, b, n_sq, rule):
    # Terminal check
    for x in lines:
        if x & b == x:
            return {k: -rule * 1e6 for k in NAMES}
        if x & a == x:
            return {k: rule * 1e6 for k in NAMES}

    A_me, A_op, empty = build_incidence(lines, a, b, n_sq)
    ne = len(empty)
    out = {}
    if ne == 0:
        return {k: 0.0 for k in NAMES}

    # Row-normalized transition (line -> its needed empty squares, equal probability!)
    k_me = A_me.sum(1)
    k_op = A_op.sum(1)
    # Note: line closer to completion has larger weight per needed square: 1/k!
    # Also exact hypergeometric / coin baseline (v3 reference)
    n = ne
    a_me = (n + 1) // 2
    a_op = n // 2
    w_hyp_me = sum(math.comb(a_me, int(k)) / math.comb(n, int(k)) for k in k_me if a_me >= int(k))
    w_hyp_op = sum(math.comb(a_op, int(k)) / math.comb(n, int(k)) for k in k_op if a_op >= int(k))
    out["v3_hyp"] = rule * (w_hyp_me - w_hyp_op) / len(lines)

    # Row-normalized incidence P (pure 1/k weight per edge — NO line count magic!)
    P_me = A_me / np.maximum(k_me[:, None], 1.0) if len(A_me) else A_me
    P_op = A_op / np.maximum(k_op[:, None], 1.0) if len(A_op) else A_op

    # 1. logdet(I + A A^T) (raw & row-normalized!)
    def ld(M):
        if len(M) == 0:
            return 0.0
        return float(np.linalg.slogdet(np.eye(len(M)) + M @ M.T)[1])
    out["v1_logdet"] = rule * (ld(A_me) - ld(A_op))
    out["norm_logdet"] = rule * (ld(P_me) - ld(P_op))

    # 2. Nuclear norm (graph energy!)
    def nuc(M):
        if len(M) == 0:
            return 0.0
        return float(np.linalg.svd(M, compute_uv=False).sum())
    out["nuc_norm"] = rule * (nuc(A_me) - nuc(A_op))
    out["norm_nuc"] = rule * (nuc(P_me) - nuc(P_op))

    # 3. Pure Self-Consistent Two-Side Field on bipartite (lines <-> empty squares)!
    # Notice: symmetric to chess SCF (pieces <-> squares)!
    # Each line starts with m=1. Square control pw = aw/(aw+ab+1).
    # Wait: a line is STRONG if ALL its needed squares are controlled (product!) OR mean (sum)!
    # Test BOTH additive (exact chess SCF analogue!) and multiplicative (AND-gate / completion prob!)!
    mw = np.ones(len(A_me))
    mb = np.ones(len(A_op))
    for step in range(1, 5):
        aw = (mw @ P_me) if len(mw) else np.zeros(ne)
        ab = (mb @ P_op) if len(mb) else np.zeros(ne)
        pw = aw / (aw + ab + 1.0)
        pb = ab / (aw + ab + 1.0)
        # Additive SCF (exact same equation as chess!)
        mw_n = (P_me @ pw) if len(mw) else np.zeros(0)
        mb_n = (P_op @ pb) if len(mb) else np.zeros(0)
        mw = 1.0 + mw_n
        mb = 1.0 + mb_n
        if step in (1, 2, 3, 4):
            out[f"scf_add_k{step}"] = rule * float(mw.sum() - mb.sum())

    # Multiplicative/completion SCF (line completion prob = prod of square probabilities! Zero params!)
    mw = np.ones(len(A_me))
    mb = np.ones(len(A_op))
    for step in range(1, 5):
        # Threat pressure on empty square e = 1 - prod(1 - p_line) or sum(mw)
        aw = (mw @ P_me) if len(mw) else np.zeros(ne)
        ab = (mb @ P_op) if len(mb) else np.zeros(ne)
        # Probability empty square e goes to me vs op (turn-symmetric + natural prior 0.5)
        pw = (0.5 + aw) / (1.0 + aw + ab)
        pb = (0.5 + ab) / (1.0 + aw + ab)
        # Line completion probability = prod_{e in line} p(e) (in log-space!)
        if len(A_me):
            mw = np.exp(A_me @ np.log(np.maximum(pw, 1e-12)))
        if len(A_op):
            mb = np.exp(A_op @ np.log(np.maximum(pb, 1e-12)))
        if step in (1, 2, 3, 4):
            out[f"scf_mul_k{step}"] = rule * float(mw.sum() - mb.sum())

    # 4. Ising / tanh BP (exact chess analogue!)
    hw = np.ones(len(A_me))
    hb = np.ones(len(A_op))
    for step in range(1, 5):
        field = ((hw @ P_me) if len(hw) else np.zeros(ne)) - ((hb @ P_op) if len(hb) else np.zeros(ne))
        spin = np.tanh(field)
        hw = 0.5 * (1.0 + (P_me @ np.maximum(0.0, spin))) if len(hw) else hw
        hb = 0.5 * (1.0 + (P_op @ np.maximum(0.0, -spin))) if len(hb) else hb
        if step == 4:
            out["ising_k4"] = rule * float(hw.sum() - hb.sum())

    # 5. Pure empty-square control (who dominates more empty squares!)
    aw0 = P_me.sum(0) if len(P_me) else np.zeros(ne)
    ab0 = P_op.sum(0) if len(P_op) else np.zeros(ne)
    out["empty_ctrl"] = rule * float((aw0 > ab0).sum() - (ab0 > aw0).sum())

    # 6. Raw active line count (control)
    out["raw_cnt"] = rule * float(len(A_me) - len(A_op))
    out["inv_k_sum"] = rule * float(P_me.sum() - P_op.sum())  # == len(A_me) - len(A_op)
    out["line_weight"] = rule * float((1.0 / np.maximum(k_me, 1.0)).sum() - (1.0 / np.maximum(k_op, 1.0)).sum())

    return out


NAMES = [
    "v3_hyp", "v1_logdet", "norm_logdet", "nuc_norm", "norm_nuc",
    "scf_add_k1", "scf_add_k2", "scf_add_k3", "scf_add_k4",
    "scf_mul_k1", "scf_mul_k2", "scf_mul_k3", "scf_mul_k4",
    "ising_k4", "empty_ctrl", "raw_cnt", "line_weight",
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
            r = eval_all(lines, b, a | x, n_sq, rule)
            vals.append([-r[k] for k in NAMES])
            if abs(r["v3_hyp"]) > 1e5:
                has_imm = True
        arr = np.array(vals)  # (n_opts, n_names)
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

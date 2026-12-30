"""Helium Probe 5: compare zero-parameter Reciprocal SCF variants (pure nk_log, nk_sqrt,
mean-field capacity + safe mobility, turn-aware exchange, king-zone barrier, pawn-advance potential)
against mat and astra_v2 on test (fens.txt) and holdout (data.txt rows 2001-4000)."""
import math
import random
import sys
import time
from pathlib import Path
from itertools import islice

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import astra_vacancy as av


MAT = (0, 1, 3, 3, 5, 9, 0)
KING_ADJ = [
    [(r + dr) * 8 + (f + df)
     for dr in (-1, 0, 1) for df in (-1, 0, 1)
     if (dr or df) and 0 <= r + dr < 8 and 0 <= f + df < 8]
    for sq in range(64)
    for r, f in [divmod(sq, 8)]
]


def empty_mf_degree(b: chess.Board, color: bool, sqs, n_occ: int):
    """Game-agnostic mean-field capacity: expected # of targets of piece at `s`
    under uniform random occupancy density (n_occ - 1) / 63 on the remaining sites.
    Zero piece-type hardcoding: computed directly from the piece's empty-board rays!"""
    # Exact geometric probability that d-1 intervening squares are empty:
    q = [math.comb(64 - n_occ, k) / math.comb(63, k) for k in range(7)]
    caps = np.empty(len(sqs), dtype=np.float64)
    for i, s in enumerate(sqs):
        pt = b.piece_type_at(s)
        if pt == chess.PAWN:
            # Diagonal attacks + 1-square push potential (no hardcoded rank bonuses!)
            caps[i] = float(chess.BB_PAWN_ATTACKS[color][s].bit_count())
        elif pt == chess.KNIGHT:
            caps[i] = float(chess.BB_KNIGHT_ATTACKS[s].bit_count())
        elif pt == chess.KING:
            caps[i] = 64.0
        else:
            r0, f0 = divmod(s, 8)
            dirs = ()
            if pt in (chess.BISHOP, chess.QUEEN):
                dirs += ((1, 1), (1, -1), (-1, 1), (-1, -1))
            if pt in (chess.ROOK, chess.QUEEN):
                dirs += ((1, 0), (-1, 0), (0, 1), (0, -1))
            total = 0.0
            for dr, df in dirs:
                d = 1
                r, f = r0 + dr, f0 + df
                while 0 <= r < 8 and 0 <= f < 8:
                    total += q[d - 1]
                    d += 1
                    r += dr
                    f += df
            caps[i] = total
    return caps


def side_mats(b: chess.Board, color: bool):
    occ = b.occupied_co[color]
    sqs = list(chess.scan_forward(occ))
    n = len(sqs)
    A = np.zeros((n, 64), dtype=np.float64)
    D = np.zeros((n, 64), dtype=np.float64)
    for i, s in enumerate(sqs):
        att_all = b.attacks_mask(s)
        t_all = list(chess.scan_forward(att_all))
        if t_all:
            D[i, t_all] = 1.0
        t_mov = list(chess.scan_forward(att_all & ~occ))
        if t_mov:
            A[i, t_mov] = 1.0
    return sqs, A, D


def rscf_core(D_me, D_op, A_me, A_op, me_sqs, op_sqs, is_k_me, is_k_op, init_w, init_b, mode, iters=4):
    """Run reciprocal-conductance SCF with zero fitted parameters."""
    mw = init_w.copy()
    mb = init_b.copy()
    for _ in range(iters):
        mw_eff = np.where(is_k_me, 64.0, np.maximum(mw, 0.5))
        mb_eff = np.where(is_k_op, 64.0, np.maximum(mb, 0.5))
        gw = (1.0 / mw_eff) @ D_me
        gb = (1.0 / mb_eff) @ D_op
        denom = gw + gb
        pw = np.divide(gw, denom, out=np.full(64, 0.5), where=denom > 0)
        pb = np.divide(gb, denom, out=np.full(64, 0.5), where=denom > 0)
        mob_w = A_me @ pw
        mob_b = A_op @ pb
        if mode == "log":
            cap_w = 1.0 + mob_w
            cap_b = 1.0 + mob_b
        elif mode == "sqrt":
            cap_w = 1.0 + np.sqrt(mob_w)
            cap_b = 1.0 + np.sqrt(mob_b)
        elif mode == "mf":
            # Intrinsic mean-field capacity + safe local mobility (both in same units!)
            cap_w = init_w + mob_w
            cap_b = init_b + mob_b
        elif mode == "mf_log":
            cap_w = init_w + np.log1p(mob_w)
            cap_b = init_b + np.log1p(mob_b)
        mw = np.where(is_k_me, 64.0, cap_w)
        mb = np.where(is_k_op, 64.0, cap_b)
    # Final conductance and survival
    mw_eff = np.where(is_k_me, 64.0, np.maximum(mw, 0.5))
    mb_eff = np.where(is_k_op, 64.0, np.maximum(mb, 0.5))
    gw = (1.0 / mw_eff) @ D_me
    gb = (1.0 / mb_eff) @ D_op
    denom = gw + gb
    pw = np.divide(gw, denom, out=np.full(64, 0.5), where=denom > 0)
    pb = np.divide(gb, denom, out=np.full(64, 0.5), where=denom > 0)
    r_att_w = np.divide(1.0, gb[me_sqs], out=np.full(len(me_sqs), 1e9), where=gb[me_sqs] > 0)
    r_att_b = np.divide(1.0, gw[op_sqs], out=np.full(len(op_sqs), 1e9), where=gw[op_sqs] > 0)
    sw = np.where(gw[me_sqs] > 0, np.minimum(1.0, r_att_w / np.maximum(mw, 1e-9)), np.where(gb[me_sqs] > 0, 0.0, 1.0))
    sb = np.where(gb[op_sqs] > 0, np.minimum(1.0, r_att_b / np.maximum(mb, 1e-9)), np.where(gw[op_sqs] > 0, 0.0, 1.0))
    sw = np.where(is_k_me, 1.0, sw)
    sb = np.where(is_k_op, 1.0, sb)
    return mw, mb, sw, sb, pw, pb, gw, gb


def eval_all(b: chess.Board):
    if b.is_checkmate():
        return {k: -1e9 for k in NAMES}
    if b.is_stalemate() or b.is_insufficient_material():
        return {k: 0.0 for k in NAMES}

    me = b.turn
    op = not me
    me_sqs, A_me, D_me = side_mats(b, me)
    op_sqs, A_op, D_op = side_mats(b, op)
    k_me = b.king(me)
    k_op = b.king(op)
    is_k_me = np.array([s == k_me for s in me_sqs])
    is_k_op = np.array([s == k_op for s in op_sqs])
    nk_me = ~is_k_me
    nk_op = ~is_k_op
    n_occ = b.occupied.bit_count()

    out = {}
    out["mat"] = (
        sum(MAT[b.piece_type_at(s)] for s in me_sqs)
        - sum(MAT[b.piece_type_at(s)] for s in op_sqs)
    )
    out["astra_v2"] = av.static(b)[4]

    ones_w = np.ones(len(me_sqs))
    ones_b = np.ones(len(op_sqs))
    mf_w = empty_mf_degree(b, me, me_sqs, n_occ)
    mf_b = empty_mf_degree(b, op, op_sqs, n_occ)
    # Control: pure mean-field empty-board capacity (no SCF, no piece prices!)
    out["mf_only"] = float(mf_w[nk_me].sum() - mf_b[nk_op].sum())

    # 1. Pure nk_log (no mf)
    mw, mb, sw, sb, pw, pb, gw, gb = rscf_core(D_me, D_op, A_me, A_op, me_sqs, op_sqs, is_k_me, is_k_op, ones_w, ones_b, "log", 3)
    kz_me = [k_me] + KING_ADJ[k_me]
    kz_op = [k_op] + KING_ADJ[k_op]
    k_safe = float(pw[kz_me].mean() - pb[kz_op].mean())
    out["nk_log_k3"] = float((sw[nk_me] * np.log1p(mw[nk_me])).sum() - (sb[nk_op] * np.log1p(mb[nk_op])).sum())
    out["nk_log_ksafe"] = out["nk_log_k3"] + k_safe

    # 2. Pure nk_sqrt (variance-stabilized, no mf)
    mw_s, mb_s, sw_s, sb_s, pw_s, pb_s, gw_s, gb_s = rscf_core(D_me, D_op, A_me, A_op, me_sqs, op_sqs, is_k_me, is_k_op, ones_w, ones_b, "sqrt", 3)
    out["nk_sqrt_k3"] = float((sw_s[nk_me] * mw_s[nk_me]).sum() - (sb_s[nk_op] * mb_s[nk_op]).sum())
    lb_s = (1.0 - sb_s[nk_op]) * mb_s[nk_op]
    lw_s = (1.0 - sw_s[nk_me]) * mw_s[nk_me]
    out["nk_sqrt_turn"] = float(
        mw_s[nk_me].sum() - mb_s[nk_op].sum()
        + (float(lb_s.max()) if len(lb_s) else 0.0)
        - (float(np.sort(lw_s)[-2]) if len(lw_s) > 1 else 0.0)
    )

    # 3. Mean-field capacity + safe mobility (pure geometry, ZERO piece prices!)
    # Check BOTH `mf` (cap = mf + mob) and `mf_log` (cap = mf + log1p(mob))
    for mode in ("mf", "mf_log"):
        m1, m2, s1, s2, p1, p2, g1, g2 = rscf_core(D_me, D_op, A_me, A_op, me_sqs, op_sqs, is_k_me, is_k_op, mf_w, mf_b, mode, 3)
        out[f"rscf_{mode}_nosw"] = float(m1[nk_me].sum() - m2[nk_op].sum())
        out[f"rscf_{mode}_sw"] = float((s1[nk_me] * m1[nk_me]).sum() - (s2[nk_op] * m2[nk_op]).sum())
        l1 = (1.0 - s1[nk_me]) * m1[nk_me]
        l2 = (1.0 - s2[nk_op]) * m2[nk_op]
        ks = float(p1[kz_me].mean() - p2[kz_op].mean())
        out[f"rscf_{mode}_turn"] = float(
            m1[nk_me].sum() - m2[nk_op].sum()
            + (float(l2.max()) if len(l2) else 0.0)
            - (float(np.sort(l1)[-2]) if len(l1) > 1 else 0.0)
        )
        out[f"rscf_{mode}_full"] = out[f"rscf_{mode}_turn"] + ks

        # Exact hard SEE using emergent m1/m2 (NO hardcoded piece types!)
        if mode == "mf_log":
            v_em = {s: (1e6 if s == k_me else float(m1[i])) for i, s in enumerate(me_sqs)}
            v_em.update({s: (1e6 if s == k_op else float(m2[i])) for i, s in enumerate(op_sqs)})
            # Also king-exclusion in attacker list when target defended!
            att_l_me = [[] for _ in range(64)]
            att_l_op = [[] for _ in range(64)]
            for i, s in enumerate(me_sqs):
                if s == k_me:
                    continue
                for t in np.flatnonzero(D_me[i]):
                    att_l_me[t].append(v_em[s])
            for i, s in enumerate(op_sqs):
                if s == k_op:
                    continue
                for t in np.flatnonzero(D_op[i]):
                    att_l_op[t].append(v_em[s])
            for lst in att_l_me: lst.sort()
            for lst in att_l_op: lst.sort()
            def hsee(sq, target_is_me):
                atk = att_l_op[sq] if target_is_me else att_l_me[sq]
                dfn = att_l_me[sq] if target_is_me else att_l_op[sq]
                if not atk:
                    return 0.0
                seq = [v_em[sq]]
                i = j = 0
                while i < len(atk):
                    seq.append(atk[i]); i += 1
                    if j < len(dfn):
                        seq.append(dfn[j]); j += 1
                    else:
                        break
                g = 0.0
                for d in range(len(seq) - 2, -1, -1):
                    g = max(0.0, seq[d] - g)
                return g
            # King can take undefended pieces
            for s in op_sqs:
                if s != k_op and not att_l_op[s] and (b.attacks_mask(k_me) & (1 << s)):
                    att_l_me[s].append(1e6)
            for s in me_sqs:
                if s != k_me and not att_l_me[s] and (b.attacks_mask(k_op) & (1 << s)):
                    att_l_op[s].append(1e6)
            # Clean check: for undefended piece attacked by king, gain = v_em[sq]
            mt = [hsee(s, False) for s in op_sqs if s != k_op]
            ot = [hsee(s, True) for s in me_sqs if s != k_me]
            # Wait: check king capture explicitly
            for idx_s, s in enumerate(op_sqs):
                if s != k_op and not att_l_op[s] and (b.attacks_mask(k_me) & (1 << s)):
                    mt[idx_s if s < k_op else idx_s - 1] = v_em[s]
            base = float(m1[nk_me].sum() - m2[nk_op].sum())
            # Exact turn-aware: me wins best threat OR saves biggest own threat (if op has 2 threats, loses 2nd!)
            mt_s = sorted(mt, reverse=True)
            ot_s = sorted(ot, reverse=True)
            # Also add reciprocal survival average for smooth positional bonus!
            out["mf_log_see"] = base + (mt_s[0] if mt_s else 0.0) - (ot_s[1] if len(ot_s) > 1 else 0.0)
            out["mf_log_see_ks"] = out["mf_log_see"] + ks
            # Empty-square territory (negative space!)
            empty_m = np.array([not bool(b.occupied & (1 << s)) for s in range(64)])
            emp_t = float(p1[empty_m].mean() - p2[empty_m].mean())
            out["mf_log_see_emp"] = out["mf_log_see"] + ks + emp_t
            # Compare with **pure reciprocal** (no sorting, soft exchange = sum of 1/(1+...)!)
            out["mf_log_sumsee"] = base + 0.5 * (sum(mt) - sum(ot)) + ks + emp_t

    return out


NAMES = [
    "mat", "astra_v2", "mf_only",
    "nk_log_k3", "nk_log_ksafe",
    "nk_sqrt_k3", "nk_sqrt_turn",
    "rscf_mf_nosw", "rscf_mf_sw", "rscf_mf_turn", "rscf_mf_full",
    "rscf_mf_log_nosw", "rscf_mf_log_sw", "rscf_mf_log_turn", "rscf_mf_log_full",
    "mf_log_see", "mf_log_see_ks", "mf_log_see_emp", "mf_log_sumsee",
]


def run_split(label, lines):
    rng = random.Random(0)
    t0 = time.time()
    sign_ok = {k: 0 for k in NAMES}
    qsign_ok = {k: 0 for k in NAMES}
    hit_ok = {k: 0 for k in NAMES}
    qhit_ok = {k: 0 for k in NAMES}
    preds = {k: [] for k in NAMES}
    targets = []
    n_sign = n_qsign = n_all = n_q = 0
    for idx, line in enumerate(lines, 1):
        fen, cp_s, best = line.strip().split(";")
        cp = int(cp_s)
        b = chess.Board(fen)
        best_mv = chess.Move.from_uci(best)
        is_quiet = not b.is_capture(best_mv)
        sc0 = eval_all(b)
        n_all += 1
        if is_quiet:
            n_q += 1
        targets.append(math.tanh(cp / 400.0))
        for k in NAMES:
            preds[k].append(sc0[k])
        if abs(cp) > 50:
            n_sign += 1
            if is_quiet:
                n_qsign += 1
            for k in NAMES:
                if (round(sc0[k], 10) > 0) == (cp > 0):
                    sign_ok[k] += 1
                    if is_quiet:
                        qsign_ok[k] += 1
        moves = list(b.legal_moves)
        tie = [rng.random() for _ in moves]
        child_scores = {k: [] for k in NAMES}
        for m in moves:
            b.push(m)
            cs = eval_all(b)
            b.pop()
            for k in NAMES:
                child_scores[k].append(-cs[k])
        for k in NAMES:
            best_i = max(range(len(moves)), key=lambda i: (child_scores[k][i], tie[i]))
            if moves[best_i].uci() == best:
                hit_ok[k] += 1
                if is_quiet:
                    qhit_ok[k] += 1
    y = np.array(targets)
    print(f"\n=== {label}: {n_all} pos (quiet={n_q}, sign={n_sign}) in {time.time()-t0:.1f}s ===")
    print(f"{'evaluator':18s} {'sign%':>7s} {'qsign%':>7s} {'hit%':>7s} {'qhit%':>7s} {'corr':>7s}")
    print("-" * 58)
    for k in NAMES:
        x = np.clip(np.array(preds[k], dtype=np.float64), -1e6, 1e6)
        corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else 0.0
        print(
            f"{k:18s} {100*sign_ok[k]/n_sign:6.2f}% {100*qsign_ok[k]/n_qsign:6.2f}% "
            f"{100*hit_ok[k]/n_all:6.2f}% {100*qhit_ok[k]/n_q:6.2f}% {corr:7.3f}"
        )


def main():
    p = Path(__file__).resolve().parent
    test_lines = (p / "fens.txt").read_text().splitlines()
    with (p / "data.txt").open() as f:
        hold_lines = list(islice(f, 2000, 4000))
    run_split("TEST fens.txt", test_lines)
    run_split("HOLDOUT data.txt[2000:4000]", hold_lines)


if __name__ == "__main__":
    main()

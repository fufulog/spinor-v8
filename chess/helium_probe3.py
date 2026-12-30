"""Helium Probe 3: Reciprocal-Conductance SCF (G = sum 1/m) — zero piece values, zero sorting, pure physics."""
import math
import random
import sys
import time
from pathlib import Path
from collections import defaultdict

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


def side_mats(b: chess.Board, color: bool):
    occ = b.occupied_co[color]
    sqs = list(chess.scan_forward(occ))
    n = len(sqs)
    A = np.zeros((n, 64), dtype=np.float64)
    # Include empty squares + enemy pieces (standard attacks_mask & ~occ)
    # Wait: also include OWN occupied squares for defense!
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


def eval_all(b: chess.Board, collect_vals=None):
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
    out = {}

    # Controls: material & Astra v2
    out["mat"] = (
        sum(MAT[b.piece_type_at(s)] for s in me_sqs)
        - sum(MAT[b.piece_type_at(s)] for s in op_sqs)
    )
    out["astra_v2"] = av.static(b)[4]  # 'both' (zero-param chess-specific reference)

    # ---- Family R1: Pure Reciprocal-Conductance SCF (G_c = sum 1/m, p_c = G_c/(G_w+G_b), m = 1 + A @ p_c) ----
    # Note: ZERO piece types, ZERO constants except 1 (unit mass / unit idle conductance).
    mw = np.ones(len(me_sqs))
    mb = np.ones(len(op_sqs))
    for step in range(1, 9):
        gw = (1.0 / np.maximum(mw, 1.0)) @ D_me
        gb = (1.0 / np.maximum(mb, 1.0)) @ D_op
        # Square control probability (pure parallel conductance ratio!)
        # Wait: add 0 or small eps when both 0
        denom = gw + gb
        pw = np.where(denom > 0, gw / denom, 0.5)
        pb = np.where(denom > 0, gb / denom, 0.5)
        # Emergent piece value = 1 + safe reachable mobility (using D or A? Use A: real moves!)
        # Note: king's mobility isn't piece value, don't let king inflate — wait, keep ALL pieces identical first!
        mw = 1.0 + A_me @ pw
        mb = 1.0 + A_op @ pb
        if step in (1, 2, 3, 4, 8):
            out[f"rscf_raw_k{step}"] = float(mw.sum() - mb.sum())
            # Also with conductance-based exchange risk!
            def risk_vec(m_u, sqs_u, g_att, g_def, is_k):
                # If g_att == 0: 0 risk. If g_def == 0: full loss m_u.
                # Else: max(0, m_u - 1/g_att)
                r_att = np.where(g_att > 0, 1.0 / np.maximum(g_att, 1e-12), 1e9)
                loss = np.where(
                    g_att <= 0, 0.0,
                    np.where(g_def <= 0, m_u, np.maximum(0.0, m_u - r_att))
                )
                return np.where(is_k, 0.0, loss)
            rw = risk_vec(mw, me_sqs, gb[me_sqs], gw[me_sqs], is_k_me)
            rb = risk_vec(mb, op_sqs, gw[op_sqs], gb[op_sqs], is_k_op)
            # Net: value + opponent's exposed loss - own exposed loss
            out[f"rscf_ex_k{step}"] = float((mw.sum() - mb.sum()) + 0.5 * (rb.sum() - rw.sum()))
            if step == 4:
                # Turn-aware: me gets MAX immediate capture (rb.max()) vs half hanging risk!
                best_me = float(rb.max()) if len(rb) else 0.0
                out["rscf_turn_k4"] = float((mw.sum() - mb.sum()) + best_me - rw.sum() * 0.5 + rb.sum() * 0.25)
                if collect_vals is not None:
                    for i, s in enumerate(me_sqs):
                        collect_vals[b.piece_type_at(s)].append(float(mw[i]))
                    for i, s in enumerate(op_sqs):
                        collect_vals[b.piece_type_at(s)].append(float(mb[i]))

    # ---- Family R2: FULL coupled survival inside the loop (risk feeds back into m!) ----
    mw = np.ones(len(me_sqs))
    mb = np.ones(len(op_sqs))
    for step in range(1, 9):
        gw = (1.0 / np.maximum(mw, 1.0)) @ D_me
        gb = (1.0 / np.maximum(mb, 1.0)) @ D_op
        denom = gw + gb
        pw = np.where(denom > 0, gw / denom, 0.5)
        pb = np.where(denom > 0, gb / denom, 0.5)
        # Piece's raw capacity from safe control
        cap_w = 1.0 + A_me @ pw
        cap_b = 1.0 + A_op @ pb
        # Survival fraction (smooth harmonic attenuation when attacked by cheaper piece!)
        # r_att = 1/g_att; if g_def == 0, survives only if unattacked (1/(1+g_att*cap))
        # if g_def > 0, suffers only if cap > r_att: ratio = min(1, (1 + r_att) / (1 + cap))?
        # Even cleaner zero-param:
        #   own_cost = 1 / cap (my conductance)
        #   Wait: if defended, survival = min(1, r_att / cap); if undefended, 0 if attacked else 1!
        # Soft version:
        def surv_frac(cap, sqs_u, g_att, g_def, is_k):
            r_att = np.where(g_att > 0, 1.0 / np.maximum(g_att, 1e-12), 1e9)
            s_def = np.minimum(1.0, r_att / np.maximum(cap, 1e-12))
            s_und = np.where(g_att > 0, 0.0, 1.0)
            s = np.where(g_def > 0, s_def, s_und)
            return np.where(is_k, 1.0, s)
        # Wait: if piece is attacked, it loses its mass -> half-damped so it converges cleanly!
        # Notice: check BOTH direct (no damp) and turn-aware (me hits op first!)
        sw = surv_frac(cap_w, me_sqs, gb[me_sqs], gw[me_sqs], is_k_me)
        sb = surv_frac(cap_b, op_sqs, gw[op_sqs], gb[op_sqs], is_k_op)
        # Wait: don't zero out cap for conductance if piece is merely traded/hanging — keep mw = cap,
        # and readout uses sw * cap! (Test BOTH feedback and readout!)
        mw = cap_w
        mb = cap_b
        if step in (1, 2, 3, 4, 8):
            out[f"rscf_surv_k{step}"] = float((sw * cap_w).sum() - (sb * cap_b).sum())
            # Also log-mobility version (doesn't explode with queen):
            out[f"rscf_log_k{step}"] = float(
                (sw * np.log1p(cap_w)).sum() - (sb * np.log1p(cap_b)).sum()
            )

    # ---- Family R3: Conductance-weighted *log-det* (volume of independent safe options!) ----
    # Wait: use emergent square probability pw from R1 k=4!
    AW = A_me * pw[None, :]
    AB = A_op * pb[None, :]
    out["rscf_logdet"] = float(
        np.linalg.slogdet(np.eye(len(AW)) + AW @ AW.T)[1]
        - np.linalg.slogdet(np.eye(len(AB)) + AB @ AB.T)[1]
    )
    # Also conductance ratio directly over ALL empty squares (negative space!):
    empty_m = np.array([not bool(b.occupied & (1 << s)) for s in range(64)])
    out["rscf_empty"] = float(pw[empty_m].sum() - pb[empty_m].sum())
    # And over enemy king zone!
    kz_op = [k_op] + KING_ADJ[k_op]
    kz_me = [k_me] + KING_ADJ[k_me]
    out["rscf_kz"] = float(pw[kz_op].mean() - pb[kz_me].mean())
    # Combined ZERO-PARAM (no weights: army + empty territory + king zone!)
    out["rscf_ex_full"] = out["rscf_ex_k4"] + out["rscf_empty"] + 8.0 * out["rscf_kz"]

    # ---- Family R4: *No-plus-1* Pure Self-Consistent `m_i = A_i @ p`, `pw = gw/(gw+gb)` ----
    # And *Turn-First* (exact half-step: me moves first on contested occupied squares!)
    # Compare with `rscf_turn_first` where attacked enemy piece with loss > 0 gives `me` a capture!
    mw = np.ones(len(me_sqs))
    mb = np.ones(len(op_sqs))
    for step in range(1, 5):
        gw = (1.0 / np.maximum(mw, 1.0)) @ D_me
        gb = (1.0 / np.maximum(mb, 1.0)) @ D_op
        denom = gw + gb
        pw = np.where(denom > 0, gw / denom, 0.5)
        pb = np.where(denom > 0, gb / denom, 0.5)
        # Include empty pawn push reachability? No, pure D/A first!
        # Also include value of attacking an enemy piece! Wait: A_me already includes enemy squares!
        mw = 1.0 + A_me @ pw
        mb = 1.0 + A_op @ pb
    # Exact exchange using emergent m_i from R4 (vs 1/3/3/5/9!) — ZERO piece-type constants!
    v_em = {s: (1e6 if s == k_me else float(mw[i])) for i, s in enumerate(me_sqs)}
    v_em.update({s: (1e6 if s == k_op else float(mb[i])) for i, s in enumerate(op_sqs)})
    # Soft reciprocal capture contest (EXACT Astra v2 equation, but with emergent v_em — ZERO chess piece geometry!)
    # And hard SEE with v_em!
    att_l_me = [[] for _ in range(64)]
    att_l_op = [[] for _ in range(64)]
    for i, s in enumerate(me_sqs):
        for t in np.flatnonzero(D_me[i]):
            att_l_me[t].append(v_em[s])
    for i, s in enumerate(op_sqs):
        for t in np.flatnonzero(D_op[i]):
            att_l_op[t].append(v_em[s])
    for lst in att_l_me: lst.sort()
    for lst in att_l_op: lst.sort()

    def hard_see(sq, target_is_me):
        atk = att_l_op[sq] if target_is_me else att_l_me[sq]
        dfn = att_l_me[sq] if target_is_me else att_l_op[sq]
        if not atk:
            return 0.0
        # Target value
        tval = v_em[sq]
        if tval > 1e5:
            return 20.0  # check!
        seq = [tval]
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

    # Base emergent material (excluding king)
    base_em = float(mw[~is_k_me].sum() - mb[~is_k_op].sum())
    # Me to move: best win on op_sqs! And worst pending op reply on me_sqs (only when op threatens!)
    best_win_me = max((hard_see(s, False) for s in op_sqs if s != k_op), default=0.0)
    # Wait: sum of ALL threats minus own (turn-aware: me gets 1.0 * best_win_me + 0.5 * sum_rest?)
    # Even simpler pure symmetric Astra-v2-like formula:
    #   base + max_i(win_i) - max_j(lose_j)? Wait: check if me is to move, me can save max_j!
    op_threats = sorted((hard_see(s, True) for s in me_sqs if s != k_me), reverse=True)
    me_threats = sorted((hard_see(s, False) for s in op_sqs if s != k_op), reverse=True)
    # If op has 2 threats, me can only escape 1 -> op_threats[1] hurts!
    # If me has 1 threat, me can cash it -> me_threats[0] helps!
    out["rsee_em_max"] = base_em + (me_threats[0] if me_threats else 0.0) - (op_threats[1] if len(op_threats) > 1 else 0.0)
    out["rsee_em_sum"] = base_em + 0.5 * (sum(me_threats) - sum(op_threats))
    # Same with EXACT Astra v2 soft reciprocal (just `log2(win_me / win_op)`) using v_em!
    # Keep `m_i` scaled to base 2:
    out["rsee_em_log"] = base_em + math.log1p(sum(me_threats)) - math.log1p(sum(op_threats))

    # ---- Family R5: Compare with EXACT `m_i = 1 + A @ p_c` where `p_c` uses *unweighted* `att` vs *1/m* ----
    # Wait: also test **POWER** of `r_att` = `1 / sum (1/m^2)` and **exp(-m)** (Boltzmann)!
    # Boltzmann: conductance = exp(-m_i / T) -> wait, T = mean(m) (ZERO free params!)
    mw = np.ones(len(me_sqs))
    mb = np.ones(len(op_sqs))
    for step in range(1, 5):
        gw = np.exp(-mw / 2.0) @ D_me
        gb = np.exp(-mb / 2.0) @ D_op
        denom = gw + gb
        pw = np.where(denom > 0, gw / denom, 0.5)
        pb = np.where(denom > 0, gb / denom, 0.5)
        mw = 1.0 + A_me @ pw
        mb = 1.0 + A_op @ pb
    out["bscf_raw_k4"] = float(mw.sum() - mb.sum())
    # Pure ratio with exp(-m) and risk:
    gw = np.exp(-mw / 2.0) @ D_me
    gb = np.exp(-mb / 2.0) @ D_op
    # Wait: Boltzmann exchange directly in log space!
    # Just check R1's emergent `1/m` first vs Boltzmann vs `rsee_em`!

    return out


NAMES = [
    "mat", "astra_v2",
    "rscf_raw_k1", "rscf_raw_k2", "rscf_raw_k3", "rscf_raw_k4", "rscf_raw_k8",
    "rscf_ex_k1", "rscf_ex_k2", "rscf_ex_k3", "rscf_ex_k4", "rscf_ex_k8",
    "rscf_turn_k4",
    "rscf_surv_k1", "rscf_surv_k2", "rscf_surv_k3", "rscf_surv_k4", "rscf_surv_k8",
    "rscf_log_k1", "rscf_log_k2", "rscf_log_k3", "rscf_log_k4", "rscf_log_k8",
    "rscf_logdet", "rscf_empty", "rscf_kz", "rscf_ex_full",
    "rsee_em_max", "rsee_em_sum", "rsee_em_log",
    "bscf_raw_k4",
]


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    lines = Path(__file__).with_name("fens.txt").read_text().splitlines()[:limit]
    rng = random.Random(0)
    t0 = time.time()

    sign_ok = {k: 0 for k in NAMES}
    qsign_ok = {k: 0 for k in NAMES}
    hit_ok = {k: 0 for k in NAMES}
    qhit_ok = {k: 0 for k in NAMES}
    preds = {k: [] for k in NAMES}
    targets = []
    pvals = defaultdict(list)
    n_sign = n_qsign = n_all = n_q = 0

    for idx, line in enumerate(lines, 1):
        fen, cp_s, best = line.split(";")
        cp = int(cp_s)
        b = chess.Board(fen)
        best_mv = chess.Move.from_uci(best)
        is_quiet = not b.is_capture(best_mv)
        sc0 = eval_all(b, collect_vals=pvals)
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

        if idx % 500 == 0:
            print(f"[{idx}/{limit}] {time.time() - t0:.1f}s", flush=True)

    y = np.array(targets)
    print(f"\nEmergent piece values (rscf k=4 mean, ratio to pawn):")
    mp = np.mean(pvals[chess.PAWN])
    for pt, nm in ((1, "P"), (2, "N"), (3, "B"), (4, "R"), (5, "Q"), (6, "K")):
        v = np.mean(pvals[pt])
        print(f"  {nm}: {v:.3f} (ratio {v/mp:.2f})")

    print(f"\nDone {n_all} pos (quiet={n_q}, sign={n_sign}, qsign={n_qsign}) in {time.time()-t0:.1f}s")
    print(f"{'evaluator':16s} {'sign%':>7s} {'qsign%':>7s} {'hit%':>7s} {'qhit%':>7s} {'corr':>7s}")
    print("-" * 56)
    for k in NAMES:
        x = np.array(preds[k], dtype=np.float64)
        x = np.clip(x, -1e6, 1e6)
        corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else 0.0
        print(
            f"{k:16s} {100*sign_ok[k]/n_sign:6.2f}% {100*qsign_ok[k]/n_qsign:6.2f}% "
            f"{100*hit_ok[k]/n_all:6.2f}% {100*qhit_ok[k]/n_q:6.2f}% {corr:7.3f}"
        )


if __name__ == "__main__":
    main()

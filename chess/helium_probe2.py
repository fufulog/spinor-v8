"""Helium Probe 2: full 2000-pos test of zero-parameter, game-agnostic physics/algebra operators."""
import math
import random
import sys
import time
from pathlib import Path

import chess
import numpy as np


PIECE_VAL = (0, 1, 3, 3, 5, 9, 0)

KING_ADJ = []
for sq in range(64):
    r, f = divmod(sq, 8)
    KING_ADJ.append([
        (r + dr) * 8 + (f + df)
        for dr in (-1, 0, 1) for df in (-1, 0, 1)
        if (dr or df) and 0 <= r + dr < 8 and 0 <= f + df < 8
    ])

I64 = np.eye(64, dtype=np.float64)


def side_mats(b: chess.Board, color: bool):
    occ = b.occupied_co[color]
    sqs = list(chess.scan_forward(occ))
    n = len(sqs)
    A = np.zeros((n, 64), dtype=np.float64)
    # Also separate pawn pushes for future reachability (non-capture legal-ish forward moves)
    P = np.zeros((n, 64), dtype=np.float64)
    for i, s in enumerate(sqs):
        att = b.attacks_mask(s) & ~occ
        tgts = list(chess.scan_forward(att))
        if tgts:
            A[i, tgts] = 1.0
            P[i, tgts] = 1.0
        if b.piece_type_at(s) == chess.PAWN:
            d = 8 if color else -8
            p1 = s + d
            if 0 <= p1 < 64 and not (b.occupied & (1 << p1)):
                P[i, p1] = 1.0
    return sqs, A, P, occ


def build_two_hop_attack(b: chess.Board, color: bool, sqs, A):
    """Exact 2-hop attack indicator (s -> mid -> t) ignoring blockers changing except origin removed."""
    # For fast pure-bitboard 2-hop reachability (where piece moves to empty square mid, then attacks t):
    opp_occ = b.occupied_co[not color]
    all_occ = b.occupied
    n = len(sqs)
    A2 = np.zeros((n, 64), dtype=np.float64)
    for i, s in enumerate(sqs):
        pt = b.piece_type_at(s)
        mids = np.flatnonzero(A[i])
        if pt == chess.PAWN:
            d = 8 if color else -8
            p1 = s + d
            extra = [p1] if (0 <= p1 < 64 and not (all_occ & (1 << p1))) else []
            if (color and 8 <= s < 16) or (not color and 48 <= s < 56):
                p2 = s + 2 * d
                if extra and not (all_occ & (1 << p2)):
                    extra.append(p2)
            mids = list(mids) + extra
        for mid in mids:
            mid = int(mid)
            if opp_occ & (1 << mid):
                continue
            if pt == chess.PAWN:
                mask = int(chess.BB_PAWN_ATTACKS[color][mid])
            elif pt == chess.KNIGHT:
                mask = int(chess.BB_KNIGHT_ATTACKS[mid])
            elif pt == chess.KING:
                mask = int(chess.BB_KING_ATTACKS[mid])
            else:
                mask = 0
                blockers = all_occ & ~(1 << s)
                dirs = ()
                if pt in (chess.BISHOP, chess.QUEEN):
                    dirs += ((1, 1), (1, -1), (-1, 1), (-1, -1))
                if pt in (chess.ROOK, chess.QUEEN):
                    dirs += ((1, 0), (-1, 0), (0, 1), (0, -1))
                r0, f0 = divmod(int(mid), 8)
                for dr, df in dirs:
                    r, f = r0 + dr, f0 + df
                    while 0 <= r < 8 and 0 <= f < 8:
                        sq2 = r * 8 + f
                        mask |= (1 << sq2)
                        if blockers & (1 << sq2):
                            break
                        r += dr
                        f += df
            mask &= ~b.occupied_co[color]
            if mask:
                A2[i, list(chess.scan_forward(mask))] = 1.0
    return A2


def scf_step(A_me, A_op, me_sqs, op_sqs, m_me, m_op, turn_bias=0.0):
    aw = m_me @ A_me
    ab = m_op @ A_op
    # Survival on own square (turn_bias > 0 means me gets first strike on contested squares)
    def_w = aw[me_sqs]
    att_w = ab[me_sqs]
    def_b = ab[op_sqs]
    att_b = aw[op_sqs]
    # Note: zero free params when turn_bias=0; when alternating, only attacker acts.
    sig_w = (1.0 + def_w) / (1.0 + def_w + att_w)
    sig_b = (1.0 + def_b) / (1.0 + def_b + att_b)
    pw = aw / (aw + ab + 1.0)
    pb = ab / (aw + ab + 1.0)
    nm_me = sig_w * (1.0 + (A_me @ pw) / 8.0)
    nm_op = sig_b * (1.0 + (A_op @ pb) / 8.0)
    return nm_me, nm_op, sig_w, sig_b, aw, ab, pw, pb


def hard_exchange_uniform(A_me, A_op, me_sqs, op_sqs):
    """Pure turn-aware piece survival with ZERO piece prices (every piece = 1.0)
    and pure 1-ply safe-capture / hanging-piece resolution (min-recapture contest on each occupied square)."""
    att_me = A_me.sum(0)
    att_op = A_op.sum(0)
    # Count hanging pieces: if op has >0 attackers and (op_att > me_def) or (mover can capture undefended)
    # Exact alternating unit-value capture on square s when target is occupied by `victim_side`:
    # If attacker_side moves first: net gain in pieces = 1 if att >= 1 and def == 0, else
    # alternating sequence: win 1, lose 1, win 1, ... -> gain = 1 if att > def else 0!
    # Wait: if defender side moves first, they can flee (gain = 0)!
    # So on me's turn: me can win ONE hanging/overloaded op piece (max over op_sqs of (att_me > att_op)),
    # and op loses... wait: compute static risk of every piece!
    best_cap_me = 0.0
    for s in op_sqs:
        am, ao = att_me[s], att_op[s]
        if am > 0 and (ao == 0 or am > ao):
            best_cap_me = 1.0
            break
    # Also soft sum of undefended/underdefended pieces
    hang_op = sum(1.0 for s in op_sqs if att_me[s] > att_op[s])
    hang_me = sum(1.0 for s in me_sqs if att_op[s] > att_me[s])
    return best_cap_me + 0.5 * (hang_op - hang_me)


def eval_all(b: chess.Board):
    if b.is_checkmate():
        return {k: -1e9 for k in NAMES}
    if b.is_stalemate() or b.is_insufficient_material():
        return {k: 0.0 for k in NAMES}

    me = b.turn
    op = not me
    me_sqs, A_me, P_me, occ_me = side_mats(b, me)
    op_sqs, A_op, P_op, occ_op = side_mats(b, op)
    k_me = b.king(me)
    k_op = b.king(op)
    out = {}

    # 1. Material
    out["mat"] = (
        sum(PIECE_VAL[b.piece_type_at(s)] for s in me_sqs)
        - sum(PIECE_VAL[b.piece_type_at(s)] for s in op_sqs)
    )

    # 2. Raw attack count (frob^2) & v1 logdet
    att_me = A_me.sum(0)
    att_op = A_op.sum(0)
    out["raw_att"] = float(att_me.sum() - att_op.sum())
    ld_me = float(np.linalg.slogdet(np.eye(len(A_me)) + A_me @ A_me.T)[1])
    ld_op = float(np.linalg.slogdet(np.eye(len(A_op)) + A_op @ A_op.T)[1])
    out["v1_logdet"] = ld_me - ld_op

    # 3. Graph energy (nuclear norm = sum of singular values!) & Von Neumann entropy
    s_me = np.linalg.svd(A_me, compute_uv=False)
    s_op = np.linalg.svd(A_op, compute_uv=False)
    out["nuc_norm"] = float(s_me.sum() - s_op.sum())
    def vn_ent(sv):
        p = sv ** 2
        Z = p.sum()
        if Z <= 0:
            return 0.0
        p = p[p > 1e-15] / Z
        return float(-(p * np.log(p)).sum())
    out["vn_ent"] = vn_ent(s_me) - vn_ent(s_op)

    # 4. Pure piece-count + log-mobility (zero params control)
    out["cnt_plus_mob"] = float(len(me_sqs) - len(op_sqs)) + float(np.log1p(A_me.sum(1)).sum() - np.log1p(A_op.sum(1)).sum())

    # 5. Self-consistent two-side field (loops k=1,2,3,4,8) — symmetric
    m_w = np.ones(len(me_sqs))
    m_b = np.ones(len(op_sqs))
    for step in range(1, 9):
        m_w, m_b, sig_w, sig_b, aw, ab, pw, pb = scf_step(A_me, A_op, me_sqs, op_sqs, m_w, m_b)
        if step in (1, 2, 3, 4, 8):
            out[f"scf_k{step}"] = float(m_w.sum() - m_b.sum())
        if step == 4:
            # Weighted logdet: put self-consistent survival/mass into logdet(I + diag(m) A A^T)!
            MW = A_me * np.sqrt(m_w)[:, None]
            MB = A_op * np.sqrt(m_b)[:, None]
            out["scf_logdet_k4"] = float(
                np.linalg.slogdet(np.eye(len(MW)) + MW @ MW.T)[1]
                - np.linalg.slogdet(np.eye(len(MB)) + MB @ MB.T)[1]
            )
            # Surv * log(1+degree)
            out["scf_logmob_k4"] = float(
                (sig_w * np.log1p(A_me.sum(1))).sum() - (sig_b * np.log1p(A_op.sum(1))).sum()
            )
            # Backward king target weight: attack on enemy king zone!
            kz_op = np.zeros(64); kz_op[[k_op] + KING_ADJ[k_op]] = 1.0
            kz_me = np.zeros(64); kz_me[[k_me] + KING_ADJ[k_me]] = 1.0
            out["scf_king_k4"] = float(m_w.sum() - m_b.sum() + (pw @ kz_op - pb @ kz_me) / 4.0)

    # 6. Alternating turn-aware SCF (ZERO free params! First me acts to survive/strike, then op, alternating!)
    # Half-step: side's pieces that are hanging (att_opp > def_own) are attacked ONLY on opp's half-step.
    # For alternating turn: update op's survival first (since me moves NOW!), then me's survival under surviving op!
    mw_t = np.ones(len(me_sqs))
    mb_t = np.ones(len(op_sqs))
    for step in range(1, 5):
        aw = mw_t @ A_me
        ab = mb_t @ A_op
        # Me moves first: opponent pieces facing aw suffer attenuation FIRST
        sig_b = (1.0 + ab[op_sqs]) / (1.0 + ab[op_sqs] + aw[op_sqs])
        # Actually stronger physical contest: attacker beats defender by ratio^2 or sharp contest
        mb_t_mid = mb_t * sig_b
        ab_mid = mb_t_mid @ A_op
        # Now surviving op retaliates on me
        sig_w = (1.0 + aw[me_sqs]) / (1.0 + aw[me_sqs] + ab_mid[me_sqs])
        pw = aw / (aw + ab_mid + 1.0)
        pb = ab_mid / (aw + ab_mid + 1.0)
        mw_t = sig_w * (1.0 + (A_me @ pw) / 8.0)
        mb_t = sig_b * (1.0 + (A_op @ pb) / 8.0)
        out[f"scfturn_k{step}"] = float(mw_t.sum() - mb_t.sum())

    # 7. Exact uniform-value capture-contest (NO 1/3/3/5/9 prices!)
    # Test pure turn-aware survival: if mover attacks an enemy piece more than defended,
    # enemy loses it; then count surviving pieces + mobility!
    hang_op_bin = (att_me[op_sqs] > att_op[op_sqs]).astype(np.float64)
    hang_me_bin = (att_op[me_sqs] > att_me[me_sqs]).astype(np.float64)
    out["turn_surv"] = float(
        (len(me_sqs) - hang_me_bin.sum()) - (len(op_sqs) - hang_op_bin.sum())
    )
    # Continuous reciprocal survival (NO piece prices, unit=1, alternating exact order!)
    # On square s with defender c (def_c) and attacker o (att_o):
    # If o attacks undefended piece -> capture! Check soft survival on each piece:
    # Exact alternating reciprocal (unit mass) using 1 / (1 + opp_att / (1 + own_def))
    # vs turn-aware: me captures best hanging piece of op first!
    # Also combine survival with piece mobility (emergent piece value = 1 + deg/8 or log(1+deg)!)
    val_me_em = 1.0 + np.log1p(A_me.sum(1))
    val_op_em = 1.0 + np.log1p(A_op.sum(1))
    # Exact hard SEE on UNIFORM=1 vs EMERGENT log-mobility values (ZERO hardcoded prices!)
    def soft_piece_val(A_u, A_o, u_sqs, o_sqs, v_u, v_o, u_moves):
        # For each piece i of u on s: if attacked by o, compute lowest-value attacker vs defenders
        # Actually use purely continuous formula first (NO sorting/SEE script!):
        # Wait: let's test BOTH continuous Boltzmann/ratio AND escape-aware!
        au = v_u @ A_u
        ao = v_o @ A_o
        # Piece's value = v_u[i] * survival(s)
        # Escape-aware survival: a piece attacked on s is safe if it can flee to a safe square!
        # Pure game-agnostic: safe_sq(t) = (au[t] >= ao[t]) or (ao[t] == 0)
        safe_u = (ao == 0) | (au >= ao)
        can_flee = (A_u @ safe_u.astype(np.float64)) > 0
        # Only count enemy piece as trapped/lost if attacked > defended AND (not u_moves or no safe move)
        # Continuous version:
        #   if u does NOT move first: piece i is captured if ao_raw[s] > 0 and (au_raw[s] == 0 or min_att < v_u)
        att_raw_o = A_o.sum(0)
        def_raw_u = A_u.sum(0)
        # Continuous survival probability
        s_stay = (1.0 + def_raw_u[u_sqs]) / (1.0 + def_raw_u[u_sqs] + att_raw_o[u_sqs])
        # If u moves now, a piece can escape to a safe square (except only one piece moves per turn!)
        if u_moves:
            surv = np.where(can_flee, np.maximum(s_stay, 0.5), s_stay)
        else:
            surv = s_stay
        return float((v_u * surv).sum())

    # Wait: even cleaner ZERO-PARAM formula: emergent piece value = number of safe squares reachable in 2 hops!
    A2_me = build_two_hop_attack(b, me, me_sqs, A_me)
    A2_op = build_two_hop_attack(b, op, op_sqs, A_op)
    # 2-hop logdet (includes development, pins-ish, pawn pushes, future reachability!)
    out["hop2_logdet"] = float(
        np.linalg.slogdet(np.eye(len(A2_me)) + A2_me @ A2_me.T)[1]
        - np.linalg.slogdet(np.eye(len(A2_op)) + A2_op @ A2_op.T)[1]
    )
    # 2-hop minus opponent's control (safe 2-hop reachability!)
    A2_me_s = A2_me * (1.0 / (1.0 + att_op))[None, :]
    A2_op_s = A2_op * (1.0 / (1.0 + att_me))[None, :]
    out["hop2_safe_ld"] = float(
        np.linalg.slogdet(np.eye(len(A2_me_s)) + A2_me_s @ A2_me_s.T)[1]
        - np.linalg.slogdet(np.eye(len(A2_op_s)) + A2_op_s @ A2_op_s.T)[1]
    )
    # 2-hop + 1-hop combined SCF (loop k=1..4 on (A + A2/2)!) — captures future mobility & trapping!
    # Trapped queen test: queen has few safe 1-hop squares AND low safe 2-hop reach!
    m_w2 = np.ones(len(me_sqs))
    m_b2 = np.ones(len(op_sqs))
    C_me = A_me + 0.5 * A2_me
    C_op = A_op + 0.5 * A2_op
    # Keep 1-hop for attacks/defenses, 2-hop for future reachability (square value)!
    for step in range(1, 5):
        aw = m_w2 @ A_me
        ab = m_b2 @ A_op
        sig_w = (1.0 + aw[me_sqs]) / (1.0 + aw[me_sqs] + ab[me_sqs])
        sig_b = (1.0 + ab[op_sqs]) / (1.0 + ab[op_sqs] + aw[op_sqs])
        pw = aw / (aw + ab + 1.0)
        pb = ab / (aw + ab + 1.0)
        m_w2 = sig_w * (1.0 + (A_me @ pw) / 8.0 + (A2_me @ pw) / 64.0)
        m_b2 = sig_b * (1.0 + (A_op @ pb) / 8.0 + (A2_op @ pb) / 64.0)
        if step in (1, 2, 3, 4):
            out[f"scf2h_k{step}"] = float(m_w2.sum() - m_b2.sum())

    # 8. Pure 1-hop + 2-hop combined matrix (zero weighting params: binary OR of 1-hop & 2-hop!)
    # Literally "squares reachable in <= 2 moves" — pure geometric light-cone!
    # Wait: light-cone (causality/future reachability in 2 steps)!
    LC_me = np.maximum(A_me, A2_me)
    LC_op = np.maximum(A_op, A2_op)
    out["lightcone_sum"] = float(LC_me.sum() - LC_op.sum())
    out["lightcone_ld"] = float(
        np.linalg.slogdet(np.eye(len(LC_me)) + LC_me @ LC_me.T)[1]
        - np.linalg.slogdet(np.eye(len(LC_op)) + LC_op @ LC_op.T)[1]
    )

    # 9. PURE EMERGENT PIECE VALUE (from 1-hop+2-hop degree) inside ZERO-PARAM *reciprocity* capture contest!
    # Wait: test Astra-v2-style exact exchange WITH zero piece-type geometry (only position's OWN mobility/lightcone!)
    # Piece value = log1p(degree) OR 1 + deg/8 (pure graph centrality, works in ANY game with pieces!)
    def exch_val(sq, is_me_turn, val_map, attackers_w, attackers_b):
        # Sorted cheapest attackers of each side on square `sq`, negamax!
        # Pure standard reciprocal / hard alternating capture on square `sq` using dynamic `val_map`.
        if sq not in val_map:
            return 0.0
        target_is_me = bool(b.occupied_co[me] & (1 << sq))
        aw_list = sorted(val_map[u] for u in attackers_w[sq])
        ab_list = sorted(val_map[u] for u in attackers_b[sq])
        # Build capture sequence starting from attacker of target
        atk = ab_list if target_is_me else aw_list
        dfn = aw_list if target_is_me else ab_list
        if not atk:
            return 0.0
        # If target_is_me and not is_me_turn -> op can capture NOW; compute worst gain
        gain = [0.0] * (len(atk) + len(dfn) + 1)
        seq = [val_map[sq]]
        i = j = 0
        while True:
            if i >= len(atk):
                break
            seq.append(atk[i]); i += 1
            if j >= len(dfn):
                break
            seq.append(dfn[j]); j += 1
        # Backward minimax: gain[d] = max(0, seq[d] - gain[d+1])
        g = 0.0
        for d in range(len(seq) - 2, -1, -1):
            g = max(0.0, seq[d] - g)
        return g if not target_is_me else -g

    # Build attacker lists once
    att_list_me = [[] for _ in range(64)]
    att_list_op = [[] for _ in range(64)]
    for i, s in enumerate(me_sqs):
        for t in np.flatnonzero(A_me[i]):
            att_list_me[t].append(s)
    for i, s in enumerate(op_sqs):
        for t in np.flatnonzero(A_op[i]):
            att_list_op[t].append(s)

    # Dynamic piece values = 1 + A.sum(1)/8 (pure position mobility, ZERO hardcoded types!)
    # AND compare with unit=1.0!
    v_unit = {s: 1.0 for s in me_sqs + op_sqs}
    v_mob = {s: 1.0 + float(A_me[i].sum()) / 4.0 for i, s in enumerate(me_sqs)}
    v_mob.update({s: 1.0 + float(A_op[i].sum()) / 4.0 for i, s in enumerate(op_sqs)})
    v_lc = {s: 1.0 + float(LC_me[i].sum()) / 8.0 for i, s in enumerate(me_sqs)}
    v_lc.update({s: 1.0 + float(LC_op[i].sum()) / 8.0 for i, s in enumerate(op_sqs)})
    # King is terminal: can't be traded (high boundary = total army sum!)
    total_u = float(len(me_sqs) + len(op_sqs))
    for vm in (v_unit, v_mob, v_lc):
        vm[k_me] = total_u
        vm[k_op] = total_u

    for tag, vm in (("unit", v_unit), ("mob", v_mob), ("lc", v_lc)):
        base_diff = sum(vm[s] for s in me_sqs) - sum(vm[s] for s in op_sqs)
        # Turn-aware best capture for me + pending loss?
        best_win = max((exch_val(s, True, vm, att_list_me, att_list_op) for s in op_sqs), default=0.0)
        # Also penalize any currently hanging own pieces (negative exch_val!)
        # Note: if me moves, me can fix ONE hanging piece or capture ONE enemy; average/sum is a soft risk.
        risk_me = sum(exch_val(s, False, vm, att_list_me, att_list_op) for s in me_sqs)  # <= 0
        risk_op = sum(exch_val(s, True, vm, att_list_me, att_list_op) for s in op_sqs)   # >= 0
        out[f"exch_{tag}"] = base_diff + best_win + 0.5 * (risk_me + risk_op)

    # 10. Ising / tanh-atanh Belief Propagation on bipartite (pieces <-> squares), ZERO params!
    # Every piece has spin +1 (me) / -1 (op). Square s receives message from pieces attacking s.
    # Piece i updates its belief from the squares it attacks AND from its own square's balance!
    # Classic message passing: h_sq = sum(w_p), m_p = tanh(sum(h_sq)/deg)
    # (Just test clean bounded hyperbolic loop k=1..4!)
    h_me = np.ones(len(me_sqs))
    h_op = np.ones(len(op_sqs))
    for step in range(1, 5):
        # Square potential (mean-field spin on each empty/occupied square!)
        field = h_me @ A_me - h_op @ A_op
        s_spin = np.tanh(field)
        # Piece feels its own square's spin (is it supported or overwhelmed?) + reach spin!
        own_me = np.tanh(field[me_sqs])
        own_op = np.tanh(-field[op_sqs])
        h_me = (1.0 + own_me) * 0.5 * (1.0 + (A_me @ np.maximum(0.0, s_spin)) / 8.0)
        h_op = (1.0 + own_op) * 0.5 * (1.0 + (A_op @ np.maximum(0.0, -s_spin)) / 8.0)
        if step in (1, 2, 3, 4):
            out[f"ising_k{step}"] = float(h_me.sum() - h_op.sum())

    # 11. Pure 1-step & 2-step empty-square safe dominance ("negative space territory")
    em_me = (att_me > att_op)
    em_op = (att_op > att_me)
    occ_all = b.occupied
    empty_mask = np.array([not bool(occ_all & (1 << s)) for s in range(64)])
    out["empty_ctrl"] = float((em_me & empty_mask).sum() - (em_op & empty_mask).sum())
    # Pure light-cone empty-square control!
    lc_att_me = LC_me.sum(0)
    lc_att_op = LC_op.sum(0)
    out["empty_lc_ctrl"] = float(((lc_att_me > lc_att_op) & empty_mask).sum() - ((lc_att_op > lc_att_me) & empty_mask).sum())

    # 12. Pure spectral radius (Perron-Frobenius) of piece-attacked-square-to-piece transition?
    # Better: max singular value of safe A (Cheeger/spectral connectivity)
    AS_me = A_me * (att_me >= att_op)[None, :]
    AS_op = A_op * (att_op >= att_me)[None, :]
    sv_me = np.linalg.svd(AS_me, compute_uv=False)
    sv_op = np.linalg.svd(AS_op, compute_uv=False)
    out["safe_smax"] = float(sv_me[0] - sv_op[0]) if (len(sv_me) and len(sv_op)) else 0.0
    out["safe_nuc"] = float(sv_me.sum() - sv_op.sum())

    return out


NAMES = [
    "mat", "raw_att", "v1_logdet", "nuc_norm", "vn_ent", "cnt_plus_mob",
    "scf_k1", "scf_k2", "scf_k3", "scf_k4", "scf_k8",
    "scf_logdet_k4", "scf_logmob_k4", "scf_king_k4",
    "scfturn_k1", "scfturn_k2", "scfturn_k3", "scfturn_k4",
    "turn_surv",
    "hop2_logdet", "hop2_safe_ld",
    "scf2h_k1", "scf2h_k2", "scf2h_k3", "scf2h_k4",
    "lightcone_sum", "lightcone_ld",
    "exch_unit", "exch_mob", "exch_lc",
    "ising_k1", "ising_k2", "ising_k3", "ising_k4",
    "empty_ctrl", "empty_lc_ctrl",
    "safe_smax", "safe_nuc",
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
    n_sign = n_qsign = n_all = n_q = 0

    for idx, line in enumerate(lines, 1):
        fen, cp_s, best = line.split(";")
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
                if sc0[k] * cp > 0:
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

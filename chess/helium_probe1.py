"""Helium Probe 1: test distinct zero-parameter, game-agnostic physics/algebra evaluators on chess."""
import math
import random
import time
from pathlib import Path

import chess
import numpy as np


PIECE_VAL = (0, 1, 3, 3, 5, 9, 0)

KING_ADJ = []
for sq in range(64):
    r, f = divmod(sq, 8)
    adj = []
    for dr in (-1, 0, 1):
        for df in (-1, 0, 1):
            if dr == 0 and df == 0:
                continue
            nr, nf = r + dr, f + df
            if 0 <= nr < 8 and 0 <= nf < 8:
                adj.append(nr * 8 + nf)
    KING_ADJ.append(adj)

ADJ_GRID = np.zeros((64, 64), dtype=np.float64)
for sq in range(64):
    for nb in KING_ADJ[sq]:
        ADJ_GRID[sq, nb] = 1.0


def build_side_data(b: chess.Board, color: bool):
    occ = b.occupied_co[color]
    opp = b.occupied_co[not color]
    sqs = list(chess.scan_forward(occ))
    n = len(sqs)
    A = np.zeros((n, 64), dtype=np.float64)  # piece i -> attacked sq (not own)
    M = np.zeros((64, 64), dtype=np.float64)  # sq -> sq pseudo-legal attack/move
    for i, s in enumerate(sqs):
        mask = b.attacks_mask(s) & ~occ
        tgts = list(chess.scan_forward(mask))
        if tgts:
            A[i, tgts] = 1.0
            M[s, tgts] = 1.0
    return sqs, A, M, occ, opp


def build_move_dist(b: chess.Board, color: bool, max_d: int = 8):
    """Min-hop attack distance from each piece of `color` to every square (BFS on current board edges? Or 1-piece reach)."""
    occ = b.occupied_co[color]
    sqs = list(chess.scan_forward(occ))
    # Static graph BFS: piece moves to empty sqs on empty-except-other-pieces board,
    # using standard piece slide/step from current board via python-chess Board copy? Too slow.
    # Fast approximation: empty-square rays using current b.attacks_mask for step 1, then king/slider proxy?
    # Better: exact 1-piece BFS using ray masks from b.occupied!
    dist = np.full((len(sqs), 64), max_d, dtype=np.float64)
    # Just use attacks_mask on current board without moving other pieces (fast) for each step using chess.BB_*:
    # For a slider, reuse exact bitboard attacks with blockers = (all_occ ^ (1<<start))
    all_occ = b.occupied
    for i, s in enumerate(sqs):
        pt = b.piece_type_at(s)
        d = np.full(64, max_d, dtype=np.int32)
        d[s] = 0
        frontier = [s]
        step = 1
        while frontier and step < max_d:
            nxt = []
            for u in frontier:
                if pt == chess.PAWN:
                    mask = int(chess.BB_PAWN_ATTACKS[color][u])
                    push = u + (8 if color else -8)
                    if 0 <= push < 64 and not (all_occ & (1 << push)):
                        mask |= (1 << push)
                elif pt == chess.KNIGHT:
                    mask = int(chess.BB_KNIGHT_ATTACKS[u])
                elif pt == chess.KING:
                    mask = int(chess.BB_KING_ATTACKS[u])
                else:
                    # Use attacks on temporary board occupancy without moving pieces
                    tmp = b.occupied
                    b_occ_orig = tmp
                    # python-chess exposes chess.Board.attacks_mask using self.occupied
                    # Instead use BB_RANK/FILE/DIAG? Simpler: call pieces directly via a helper board?
                    # Actually b.attacks_mask(u) depends only on piece_type at u and occupied!
                    # Fastest: just ray-cast manually in Python (<=4 rays).
                    mask = 0
                    dirs = ()
                    if pt in (chess.BISHOP, chess.QUEEN):
                        dirs += ((1, 1), (1, -1), (-1, 1), (-1, -1))
                    if pt in (chess.ROOK, chess.QUEEN):
                        dirs += ((1, 0), (-1, 0), (0, 1), (0, -1))
                    r0, f0 = divmod(u, 8)
                    blockers = all_occ & ~(1 << s)
                    for dr, df in dirs:
                        r, f = r0 + dr, f0 + df
                        while 0 <= r < 8 and 0 <= f < 8:
                            sq2 = r * 8 + f
                            mask |= (1 << sq2)
                            if blockers & (1 << sq2):
                                break
                            r += dr
                            f += df
                mask &= ~occ
                for v in chess.scan_forward(mask):
                    if d[v] > step:
                        d[v] = step
                        if not (b.occupied_co[not color] & (1 << v)):
                            nxt.append(v)
            frontier = nxt
            step += 1
        dist[i] = d
    return dist


def eval_all(b: chess.Board):
    """Return vector of evaluator scores from b.turn's perspective."""
    if b.is_checkmate():
        return {k: -1e9 for k in NAMES}
    if b.is_stalemate() or b.is_insufficient_material():
        return {k: 0.0 for k in NAMES}

    me = b.turn
    op = not me
    me_sqs, A_me, M_me, occ_me, _ = build_side_data(b, me)
    op_sqs, A_op, M_op, occ_op, _ = build_side_data(b, op)
    k_me = b.king(me)
    k_op = b.king(op)
    occ_all = occ_me | occ_op
    empty = [s for s in range(64) if not (occ_all & (1 << s))]
    out = {}

    # 1. Material control
    mat_me = sum(PIECE_VAL[b.piece_type_at(s)] for s in me_sqs)
    mat_op = sum(PIECE_VAL[b.piece_type_at(s)] for s in op_sqs)
    out["mat"] = mat_me - mat_op

    # 2. Astra v1 logdet(I + A A^T)
    ld_me = np.linalg.slogdet(np.eye(len(A_me)) + A_me @ A_me.T)[1]
    ld_op = np.linalg.slogdet(np.eye(len(A_op)) + A_op @ A_op.T)[1]
    out["v1_logdet"] = ld_me - ld_op

    # 2b. Empty-square-only logdet (pure negative space!)
    if empty:
        AE_me = A_me[:, empty]
        AE_op = A_op[:, empty]
        out["empty_logdet"] = (
            np.linalg.slogdet(np.eye(len(AE_me)) + AE_me @ AE_me.T)[1]
            - np.linalg.slogdet(np.eye(len(AE_op)) + AE_op @ AE_op.T)[1]
        )
    else:
        out["empty_logdet"] = 0.0

    # 2c. Weighted-by-safety logdet (zero params: weight sq by 1/(1+opp_att))
    att_me = A_me.sum(0)
    att_op = A_op.sum(0)
    w_me = 1.0 / (1.0 + att_op)
    w_op = 1.0 / (1.0 + att_me)
    AW = A_me * w_me[None, :]
    AB = A_op * w_op[None, :]
    out["safe_logdet"] = (
        np.linalg.slogdet(np.eye(len(AW)) + AW @ AW.T)[1]
        - np.linalg.slogdet(np.eye(len(AB)) + AB @ AB.T)[1]
    )

    # 2d. Information ratio / Fisher logdet(I + K_me (I+K_op)^-1) - sym
    # K = A^T A (64x64)
    K_me = A_me.T @ A_me
    K_op = A_op.T @ A_op
    I64 = np.eye(64)
    inv_op = np.linalg.inv(I64 + K_op)
    inv_me = np.linalg.inv(I64 + K_me)
    out["fisher_ratio"] = (
        np.linalg.slogdet(I64 + K_me @ inv_op)[1]
        - np.linalg.slogdet(I64 + K_op @ inv_me)[1]
    )

    # 3. Empty-square harmonic field (8-neighbor grid, pieces = +/-1 Dirichlet boundary)
    if empty:
        L = np.diag(ADJ_GRID.sum(1)) - ADJ_GRID
        L_EE = L[np.ix_(empty, empty)]
        phi_B = np.zeros(64)
        phi_B[me_sqs] = 1.0
        phi_B[op_sqs] = -1.0
        rhs = -L[np.ix_(empty, me_sqs + op_sqs)] @ phi_B[me_sqs + op_sqs]
        phi_E = np.linalg.solve(L_EE, rhs)
        out["empty_harm_grid"] = float(phi_E.mean())
    else:
        out["empty_harm_grid"] = 0.0

    # 4. Move-graph empty-square harmonic field (edges = grid + piece attacks!)
    if empty:
        W_mg = ADJ_GRID + M_me + M_me.T + M_op + M_op.T
        L_mg = np.diag(W_mg.sum(1)) - W_mg
        L_EE = L_mg[np.ix_(empty, empty)]
        rhs = -L_mg[np.ix_(empty, me_sqs + op_sqs)] @ phi_B[me_sqs + op_sqs]
        phi_mg = np.linalg.solve(L_EE, rhs)
        out["empty_harm_move"] = float(phi_mg.mean())
        # Also king-zone harmonic field (mean potential around enemy king minus own king)
        phi_full = phi_B.copy()
        phi_full[empty] = phi_mg
        out["king_harm_move"] = float(phi_full[KING_ADJ[k_me]].mean() + phi_full[KING_ADJ[k_op]].mean())
    else:
        out["empty_harm_move"] = 0.0
        out["king_harm_move"] = 0.0

    # 5. MODEL.md Level 6: Shannon-Moore-Anshelevich effective conductance (own pieces -> enemy king)
    def eff_cond(M, src_sqs, tgt_sq):
        W = M + M.T
        L = np.diag(W.sum(1)) - W
        src_set = set(src_sqs) - {tgt_sq}
        if not src_set:
            return 0.0
        interior = [s for s in range(64) if s not in src_set and s != tgt_sq]
        # phi = 1 on src_set, 0 on tgt_sq
        phi = np.zeros(64)
        for s in src_set:
            phi[s] = 1.0
        if interior:
            L_ii = L[np.ix_(interior, interior)] + 1e-9 * np.eye(len(interior))
            rhs = -L[np.ix_(interior, list(src_set))] @ np.ones(len(src_set))
            phi[interior] = np.linalg.solve(L_ii, rhs)
        # Total current leaving src_set = phi^T L phi
        return float(phi @ (L @ phi))

    c_me = eff_cond(M_me, me_sqs, k_op)
    c_op = eff_cond(M_op, op_sqs, k_me)
    out["kron_cond"] = math.log((c_me + 1e-6) / (c_op + 1e-6))

    # 6. Screened Laplacian resolvent (I + L_c)^-1: logdet & two-boundary bridge to enemy king
    def screened_ops(M, src_sqs, tgt_sq):
        W = M + M.T
        L = np.diag(W.sum(1)) - W
        G = np.linalg.inv(I64 + L)
        ld = np.linalg.slogdet(G)[1]  # = -log det(I + L)
        bridge = float(G[tgt_sq, src_sqs].sum())
        return -ld, bridge

    sl_me, br_me = screened_ops(M_me, me_sqs, k_op)
    sl_op, br_op = screened_ops(M_op, op_sqs, k_me)
    out["screened_logdet"] = sl_me - sl_op
    out["bridge_king"] = math.log((br_me + 1e-6) / (br_op + 1e-6))

    # 7. Multi-step move-matrix path entropy / spectral radius (directed move graph!)
    def path_ops(M):
        # Row-normalize? No, raw M counts legal paths (empowerment / causal entropic force!)
        v = np.ones(64)
        v1 = M @ v
        v2 = M @ v1
        v4 = M @ (M @ v2)
        return (
            math.log1p(v1.sum()),
            math.log1p(v2.sum()) / 2.0,
            math.log1p(v4.sum()) / 4.0,
        )

    p1m, p2m, p4m = path_ops(M_me)
    p1o, p2o, p4o = path_ops(M_op)
    out["path_ent_1"] = p1m - p1o
    out["path_ent_2"] = p2m - p2o
    out["path_ent_4"] = p4m - p4o

    # 8. Continuous-time quantum walk (exp(-i t H_c), t=1,2,3) overlap pieces -> enemy king
    def ctqw(M, src_sqs, tgt_sq):
        H = M + M.T
        evals, evecs = np.linalg.eigh(H)
        psi0 = np.zeros(64)
        psi0[src_sqs] = 1.0 / math.sqrt(len(src_sqs))
        coeffs = evecs.T @ psi0
        tot = 0.0
        for t in (1.0, 2.0, 3.0):
            amp = evecs[tgt_sq] @ (np.exp(-1j * t * evals) * coeffs)
            tot += float(abs(amp) ** 2)
        return tot

    qm = ctqw(M_me, me_sqs, k_op)
    qo = ctqw(M_op, op_sqs, k_me)
    out["ctqw_king"] = math.log((qm + 1e-6) / (qo + 1e-6))

    # 9. Empty-square Voronoi (move-graph BFS distance to each empty square!) + Sinkhorn OT
    d_me = build_move_dist(b, me, max_d=7)
    d_op = build_move_dist(b, op, max_d=7)
    min_me = d_me.min(axis=0)
    min_op = d_op.min(axis=0)
    if empty:
        out["empty_voronoi"] = float(np.sign(min_op[empty] - min_me[empty]).sum())
        out["empty_dist_sum"] = float((min_op[empty] - min_me[empty]).mean())
    else:
        out["empty_voronoi"] = 0.0
        out["empty_dist_sum"] = 0.0
    # Distance to enemy king (mean reciprocal distance = inverse distance flux!)
    out["king_flux"] = float((1.0 / (1.0 + d_me[:, k_op])).sum() - (1.0 / (1.0 + d_op[:, k_me])).sum())

    # Sinkhorn optimal transport: own pieces -> enemy pieces (K = exp(-d))
    K_s_me = np.exp(-d_me[:, op_sqs])
    K_s_op = np.exp(-d_op[:, me_sqs])
    def sinkhorn_score(K):
        # 6 Sinkhorn iterations, uniform marginals
        u = np.ones(K.shape[0]) / K.shape[0]
        v = np.ones(K.shape[1]) / K.shape[1]
        p = u.copy()
        q = v.copy()
        for _ in range(6):
            u = p / (K @ v + 1e-12)
            v = q / (K.T @ u + 1e-12)
        # Transport affinity sum (log partition / negative OT cost)
        return float((u[:, None] * K * v[None, :] * np.log(K + 1e-12)).sum())
    # Actually compare total Boltzmann affinity K.sum() vs Sinkhorn coupling cost!
    out["sinkhorn_ot"] = sinkhorn_score(K_s_me) - sinkhorn_score(K_s_op)

    # 10. Claude's mating-net pattern count (enemy king + adjacent escape squares covered)
    def mating_net(k_sq, att_u, att_d):
        zone = [k_sq] + KING_ADJ[k_sq]
        p_coin = 1.0
        p_sum = 0.0
        for s in zone:
            if att_u[s] > att_d[s]:
                p_s = 1.0
            elif att_u[s] == att_d[s]:
                p_s = 0.5
            else:
                p_s = 0.25
            p_coin *= p_s
            p_sum += p_s
        return p_coin, p_sum / len(zone)
    m_c_me, m_s_me = mating_net(k_op, att_me, att_op)
    m_c_op, m_s_op = mating_net(k_me, att_op, att_me)
    out["mate_net_prod"] = m_c_me - m_c_op
    out["mate_net_mean"] = m_s_me - m_s_op

    # 11. Self-consistent two-side field (ZERO piece values, loops k=1,2,3,4,8!)
    # Every piece starts with m=1.0.
    # At each loop: compute attack/defense, survival sigma, and mobility-weighted mass.
    m_w = np.ones(len(me_sqs))
    m_b = np.ones(len(op_sqs))
    for step in range(1, 9):
        aw = m_w @ A_me
        ab = m_b @ A_op
        # Survival of each piece on its own square:
        # Attacker advantage! Remember b.turn moves FIRST (side to move attacks get slight edge? No, symmetric first)
        def_w = aw[me_sqs]
        att_w = ab[me_sqs]
        def_b = ab[op_sqs]
        att_b = aw[op_sqs]
        sig_w = (1.0 + def_w) / (1.0 + def_w + att_w)
        sig_b = (1.0 + def_b) / (1.0 + def_b + att_b)
        # Safe square control probability
        pw = aw / (aw + ab + 1.0)
        pb = ab / (aw + ab + 1.0)
        # Update piece mass: survived mass + safe control reach (normalized to stay bounded)
        raw_w = sig_w * (1.0 + (A_me @ pw))
        raw_b = sig_b * (1.0 + (A_op @ pb))
        # Damped normalization? Or keep raw divided by typical degree (no learned params: mean over non-zero? No, fixed scale)
        # Divide by 8 (board side length) so it converges smoothly!
        m_w = sig_w * (1.0 + (A_me @ pw) / 8.0)
        m_b = sig_b * (1.0 + (A_op @ pb) / 8.0)
        if step in (1, 2, 3, 4, 8):
            out[f"scf_k{step}"] = float(m_w.sum() - m_b.sum())
        if step == 4:
            # Also safe mobility weighted by survival
            out["scf_mob_k4"] = float((sig_w * (A_me @ (aw >= ab))).sum() - (sig_b * (A_op @ (ab >= aw))).sum())

    # 12. Pure uniform survivability (m=1, just sum of (1+def)/(1+def+att) - opp)
    aw0 = A_me.sum(0)
    ab0 = A_op.sum(0)
    sw0 = (1.0 + aw0[me_sqs]) / (1.0 + aw0[me_sqs] + ab0[me_sqs])
    sb0 = (1.0 + ab0[op_sqs]) / (1.0 + ab0[op_sqs] + aw0[op_sqs])
    out["surv_1"] = float(sw0.sum() - sb0.sum())

    # 13. Hard unit exchange survival (if attacked > defended, piece dies; if turn, enemy hanging dies!)
    # Pure zero-param discrete contest: count pieces surviving + mobility on safe squares
    safe_w = (aw0 >= ab0).astype(np.float64)
    safe_b = (ab0 >= aw0).astype(np.float64)
    out["safe_mob"] = float((A_me @ safe_w).sum() - (A_op @ safe_b).sum())

    return out


NAMES = [
    "mat", "v1_logdet", "empty_logdet", "safe_logdet", "fisher_ratio",
    "empty_harm_grid", "empty_harm_move", "king_harm_move", "kron_cond",
    "screened_logdet", "bridge_king", "path_ent_1", "path_ent_2", "path_ent_4",
    "ctqw_king", "empty_voronoi", "empty_dist_sum", "king_flux", "sinkhorn_ot",
    "mate_net_prod", "mate_net_mean",
    "scf_k1", "scf_k2", "scf_k3", "scf_k4", "scf_k8", "scf_mob_k4",
    "surv_1", "safe_mob",
]


def main():
    import sys
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 600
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

        if idx % 200 == 0:
            print(f"[{idx}/{limit}] {time.time() - t0:.1f}s", flush=True)

    y = np.array(targets)
    print(f"\nDone {n_all} pos (quiet={n_q}, sign={n_sign}, qsign={n_qsign}) in {time.time()-t0:.1f}s")
    print(f"{'evaluator':18s} {'sign%':>7s} {'qsign%':>7s} {'hit%':>7s} {'qhit%':>7s} {'corr':>7s}")
    print("-" * 58)
    for k in NAMES:
        x = np.array(preds[k], dtype=np.float64)
        x = np.clip(x, -1e6, 1e6)
        corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else 0.0
        print(
            f"{k:18s} {100*sign_ok[k]/n_sign:6.2f}% {100*qsign_ok[k]/n_qsign:6.2f}% "
            f"{100*hit_ok[k]/n_all:6.2f}% {100*qhit_ok[k]/n_q:6.2f}% {corr:7.3f}"
        )


if __name__ == "__main__":
    main()

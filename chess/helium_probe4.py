"""Helium Probe 4: Schrodinger equation on negative space (H = L_me + diag(V_op)),
refined no-king rscf_v2, and Gaussian path-integral log-det partition function. Zero piece values!"""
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
I64 = np.eye(64, dtype=np.float64)
KING_ADJ = [
    [(r + dr) * 8 + (f + df)
     for dr in (-1, 0, 1) for df in (-1, 0, 1)
     if (dr or df) and 0 <= r + dr < 8 and 0 <= f + df < 8]
    for sq in range(64)
    for r, f in [divmod(sq, 8)]
]


def side_mats(b: chess.Board, color: bool):
    occ = b.occupied_co[color]
    opp = b.occupied_co[not color]
    sqs = list(chess.scan_forward(occ))
    n = len(sqs)
    A = np.zeros((n, 64), dtype=np.float64)   # legal-ish targets (not own occ)
    D = np.zeros((n, 64), dtype=np.float64)   # all attacks (incl own defense)
    M = np.zeros((64, 64), dtype=np.float64)  # sq -> sq move graph (for Laplacian)
    for i, s in enumerate(sqs):
        att_all = b.attacks_mask(s)
        t_all = list(chess.scan_forward(att_all))
        if t_all:
            D[i, t_all] = 1.0
        t_mov = list(chess.scan_forward(att_all & ~occ))
        if t_mov:
            A[i, t_mov] = 1.0
            M[s, t_mov] = 1.0
    # Also pawn push graph for real move mobility? Keep separate flag!
    return sqs, A, D, M


def side_mats_full(b: chess.Board, color: bool):
    """Includes pawn forward pushes in M/A (still zero chess weights — pure pseudo-legal moves!)."""
    occ = b.occupied_co[color]
    all_occ = b.occupied
    sqs = list(chess.scan_forward(occ))
    n = len(sqs)
    A = np.zeros((n, 64), dtype=np.float64)
    D = np.zeros((n, 64), dtype=np.float64)
    M = np.zeros((64, 64), dtype=np.float64)
    for i, s in enumerate(sqs):
        att_all = b.attacks_mask(s)
        t_all = list(chess.scan_forward(att_all))
        if t_all:
            D[i, t_all] = 1.0
        t_mov = list(chess.scan_forward(att_all & ~occ))
        if b.piece_type_at(s) == chess.PAWN:
            d = 8 if color else -8
            p1 = s + d
            if 0 <= p1 < 64 and not (all_occ & (1 << p1)):
                t_mov.append(p1)
                if (color and 8 <= s < 16) or (not color and 48 <= s < 56):
                    p2 = s + 2 * d
                    if not (all_occ & (1 << p2)):
                        t_mov.append(p2)
        if t_mov:
            A[i, t_mov] = 1.0
            M[s, t_mov] = 1.0
    return sqs, A, D, M


def schrodinger_eval(b, me_sqs, op_sqs, A_me, A_op, D_me, D_op, M_me, M_op, k_me, k_op):
    """H_me = L_me + diag(V_op): kinetic (piece movement) + potential barrier (enemy control)."""
    # Restrict to empty + occupied squares (all 64, or non-empty?)
    # Kinetic operator: symmetric graph Laplacian of side's move graph
    W_me = M_me + M_me.T
    W_op = M_op + M_op.T
    L_me = np.diag(W_me.sum(1)) - W_me
    L_op = np.diag(W_op.sum(1)) - W_op
    # Enemy potential barrier V(x) = number of enemy attacks on x!
    V_op = D_op.sum(0)
    V_me = D_me.sum(0)
    # 1. Gaussian path-integral / log-det partition function:
    #    F = log det(I + L_op + diag(V_me)) - log det(I + L_me + diag(V_op))
    #    Note: WAIT — check the SIGN!
    #    More enemy V_op raises eigenvalues of I + L_me + V_op -> LARGER log det!
    #    More own L_me (more moves!) ALSO raises eigenvalues of L_me -> LARGER log det!
    #    So separate L (freedom: +) from V (barrier: -) ->
    #      Free-energy of side c = log det(I + L_c) - log det(I + V_opp) -> wait, that decouples!
    #    What couples L_c and V_opp?
    #    **Inverse** / **resolvent** / **trace of Green's function restricted to OWN pieces**:
    #      psi_me^T (I + L_me + diag(V_op))^-1 psi_me  = survival / spreading of OWN pieces against enemy barriers!
    #    Wait: ALSO test pure log det(I + diag(1/(1+V_op)) L_me diag(1/(1+V_op)))!
    #    (Kinetic operator screened by enemy potential barriers — literally tunnel-conductance!)
    s_me = 1.0 / np.sqrt(1.0 + V_op)
    s_op = 1.0 / np.sqrt(1.0 + V_me)
    S_me = (s_me[:, None] * W_me) * s_me[None, :]
    S_op = (s_op[:, None] * W_op) * s_op[None, :]
    LS_me = np.diag(S_me.sum(1)) - S_me
    LS_op = np.diag(S_op.sum(1)) - S_op

    # Screened Laplacian log-det (Number of safe spanning trees / freedom under enemy barrier!)
    ld_s_me = float(np.linalg.slogdet(I64 + LS_me)[1])
    ld_s_op = float(np.linalg.slogdet(I64 + LS_op)[1])
    res_ld_screen = ld_s_me - ld_s_op

    # Unscreened Laplacian log-det (control)
    res_ld_raw = float(np.linalg.slogdet(I64 + L_me)[1] - np.linalg.slogdet(I64 + L_op)[1])

    # Schrodinger propagator / Green's function survival: 1_own^T (I + L_me + V_op)^-1 1_own
    # High V_op on own pieces or reachable squares -> LOW survival!
    # Low L_me (isolated/trapped) -> stays at V_op(own_sq)!
    # High L_me (mobile) -> tunnels to safe low-V squares -> HIGH survival!
    # OH!! THAT ACTUALLY CAPTURES ESCAPING ATTACKS & TUNNELING!!
    G_me = np.linalg.inv(I64 + L_me + np.diag(V_op))
    G_op = np.linalg.inv(I64 + L_op + np.diag(V_me))
    psi_me = np.zeros(64); psi_me[me_sqs] = 1.0
    psi_op = np.zeros(64); psi_op[op_sqs] = 1.0
    # Survival amplitude summed over own pieces (excluding king or including king!)
    schr_surv = float(psi_me @ (G_me @ psi_me) - psi_op @ (G_op @ psi_op))
    # King survival under enemy barrier + tunneling to enemy king!
    # Wait: Tr(G_me) over all 64 squares (total local density of states = negative space free energy!)
    schr_trace = float(np.trace(G_me) - np.trace(G_op))
    # Also log(psi^T G psi) and ground-state energy on OWN pieces (eigh of H_me = L_me + diag(V_op))
    # Wait: even simpler, **mean energy** <psi|H|psi>/||psi||^2? No, take min eigenvalue of H restricted to active!
    # Also **screened kinetic-to-barrier**: 1^T G_me 1 (sum of all Green's function entries = total safe reachability!)
    schr_tot = float(G_me.sum() - G_op.sum())
    # And **two-boundary**: 1_pieces^T G_me 1_empty vs 1_op^T G_op 1_empty
    emp = np.ones(64); emp[me_sqs] = 0.0; emp[op_sqs] = 0.0
    schr_emp = float(psi_me @ (G_me @ emp) - psi_op @ (G_op @ emp))

    # Ground-state energy of H = -A_safe + V_op? No, use **signed Hamiltonian**:
    # H = -S_me (attractive hopping through safe empty squares!)
    # Smallest eigenvalue lambda_0(-S_me) = -lambda_max(S_me)! (Perron-Frobenius ground state!)
    # Lower energy = stronger, safer, better-coordinated army!
    # Test lambda_max(S_me) and sum of positive eigenvalues / log det(I + S_me)!
    ev_me = np.linalg.eigvalsh(S_me)
    ev_op = np.linalg.eigvalsh(S_op)
    schr_gs = float(ev_me[-1] - ev_op[-1])
    # Also **free energy** log Tr exp(S) = log sum exp(ev)! (Partition function!)
    def lse(ev):
        m = ev.max()
        return float(m + np.log(np.exp(ev - m).sum()))
    schr_fe = lse(ev_me) - lse(ev_op)

    # Also test **Schrodinger with pieces-as-mass**: H_me = L_me + diag(V_op) -> min eigenvalue on occupied+reachable!
    # Simply sum of 1/(1 + lambda_i) = Tr(G_me) (already computed = schr_trace!), and **exact king-excluded** survival:
    pm_nk = psi_me.copy(); pm_nk[k_me] = 0.0
    po_nk = psi_op.copy(); po_nk[k_op] = 0.0
    schr_nk = float(pm_nk @ (G_me @ pm_nk) - po_nk @ (G_op @ po_nk))
    # Plus **diagonal** (per-piece survival: sum_i G[i, i]) — notice G[i,i] is exact return Green's function!
    schr_diag = float(np.diag(G_me)[me_sqs].sum() - np.diag(G_op)[op_sqs].sum())
    # King survival specifically (G[k_me, k_me] - G[k_op, k_op])!
    schr_king = float(G_me[k_me, k_me] - G_op[k_op, k_op])
    # **WHOA**: sum_i psi_i * (G psi)_i using ONLY V_op = (D_op > D_me) (net threat barrier!)
    # Notice: if a piece is defended, V_op_net = 0! If undefended & attacked, V_op_net > 0!
    V_net_me = np.maximum(0.0, V_op - V_me)
    V_net_op = np.maximum(0.0, V_me - V_op)
    Gn_me = np.linalg.inv(I64 + L_me + np.diag(V_net_me))
    Gn_op = np.linalg.inv(I64 + L_op + np.diag(V_net_op))
    # Wait: test G_net survival (`psi^T G_net psi`) AND `Tr(G_net)` AND `diag(G_net)[own]`!
    schr_net_surv = float(psi_me @ (Gn_me @ psi_me) - psi_op @ (Gn_op @ psi_op))
    schr_net_diag = float(np.diag(Gn_me)[me_sqs].sum() - np.diag(Gn_op)[op_sqs].sum())
    # And **screened by V_net**: S_net
    sn_me = 1.0 / np.sqrt(1.0 + V_net_me)
    sn_op = 1.0 / np.sqrt(1.0 + V_net_op)
    Sn_me = (sn_me[:, None] * W_me) * sn_me[None, :]
    Sn_op = (sn_op[:, None] * W_op) * sn_op[None, :]
    LSn_me = np.diag(Sn_me.sum(1)) - Sn_me
    LSn_op = np.diag(Sn_op.sum(1)) - Sn_op
    schr_net_ld = float(np.linalg.slogdet(I64 + LSn_me)[1] - np.linalg.slogdet(I64 + LSn_op)[1])

    # **AND**: Schrodinger **negative space** (ONLY empty squares!) -> harmonic kernel / inverse!
    # Wait: in G_me, diagonal entry G_me[s,s] is ~1 when s is blocked/attacked, SMALL when s is connected!
    # Wait! CHECK THE SIGN OF `schr_surv`!
    # Wait: for a free piece on an empty board with degree d, (I + L)^-1 has diagonal ~ 1/(1+d) -> SMALLER!
    # And sum over row (I + L)^-1 1 = 1! Because L 1 = 0!
    # OH! WHAT A HUGE CATCH!
    # (I + L) 1 = 1  ==>  (I + L)^-1 1 = 1  ==>  psi^T (I + L)^-1 psi SHRINKS with mobility when V=0!
    # Instead, **I + L** has eigenvalues 1 + lambda_i, so:
    #   - log det(I + L) GROWS with mobility (good!).
    #   - For V_op >= 0, (I + L + V_op)^-1 SHRINKS with BOTH V_op AND L!
    #   - **FIX**: To make survival shrink with V_op and GROW with L (tunneling to safe squares!),
    #     solve **Dirichlet/screened** on the *enemy-attacked potential* with **SAFE** hopping:
    #     **G_safe = (I + V_op + L_me)^-1** applied to `1` — wait, no: `(I + diag(V_op) (I + L_me)^-1)`!
    #     Actually look at `G_me = inv(I + V_op + L_me)`: on a single isolated piece (L=0), survival = 1/(1+V_op).
    #     If it connects to a SAFE square (V=0) via edge weight 1, the 2x2 matrix is [[1+V, -1], [-1, 1]]!
    #     Wait: row sum of (I + L + V)^-1 * 1: at V=0 on neighbor, `[[2+V, -1], [-1, 2]]` -> det = 3 + 2V,
    #     G[0,0] = 2/(3+2V) (vs 1/(1+V) when isolated)! For V=10: isolated = 0.091, connected = 2/23 = 0.087 (still slightly lower!).
    #     Whereas **H = -L_me** is wrong sign for kinetic energy in Schrodinger! Wait: in quantum mechanics,
    #     ground state energy of **H = L + V** is **LOWER** when the particle spreads out? NO, a constant wave has L*1=0,
    #     so putting weight on the safe neighbor gives `[0.1, 0.99]^T (L + V) [0.1, 0.99] ≈ 0.01*10 + 0.8 = 0.9` << `10`!!
    #     So **`E_0 = lambda_min(L + V)`** IS lower when you can tunnel to safe squares (AND **`(I + L + V)^-1` on `sum_j G[i,j]` = total surviving probability mass starting from piece i**!).
    #     Let's check 2x2 `[[2+V, -1], [-1, 2]] 1 = ?`:
    #       Isolated piece i at V=10: `(1+10)^-1 = 0.091`.
    #       Connected to safe sq: `G [1,1] = [3, 2+V+1] / (3+2V)` -> row sum at i = `3/(3+2V) = 3/23 = 0.130` > `0.091`!!
    #     YES!! `psi_me^T (G_me @ 1)` (NOT `G_me @ psi_me`!) measures **survival probability of a random walker starting at own pieces before being absorbed by `V_op` (rate `V_op`) or dying (rate `1`)**!!
    one = np.ones(64)
    schr_rw_surv = float(psi_me @ (G_me @ one) - psi_op @ (G_op @ one))
    schr_rwn_surv = float(psi_me @ (Gn_me @ one) - psi_op @ (Gn_op @ one))
    # Also exact **no-I** (or 1/8 decay rate) -> pure absorption by V_op? Just use I + L + V (zero params)!
    # **AND**: exact **Log-prob** surviving random walk (`log(G_me @ one)` summed over own pieces)!
    schr_rw_log = float(np.log(G_me @ one)[me_sqs].sum() - np.log(G_op @ one)[op_sqs].sum())
    # **AND**: exact **harmonic potential** of `V_op`: `u_me = (I + L_me + diag(V_op))^-1 1` -> at EVERY square!
    #   Sum over own pieces (`schr_rw_surv`) AND sum over EMPTY squares (`u_me[emp] - u_op[emp]`)!
    u_me = G_me @ one
    u_op = G_op @ one
    schr_u_emp = float((u_me - u_op)[emp > 0].sum())

    return {
        "ld_screen": res_ld_screen,
        "ld_raw": res_ld_raw,
        "schr_net_ld": schr_net_ld,
        "schr_tot": schr_tot,
        "schr_emp": schr_emp,
        "schr_gs": schr_gs,
        "schr_fe": schr_fe,
        "schr_surv": schr_surv,
        "schr_diag": schr_diag,
        "schr_king": schr_king,
        "schr_rw_surv": schr_rw_surv,
        "schr_rwn_surv": schr_rwn_surv,
        "schr_rw_log": schr_rw_log,
        "schr_u_emp": schr_u_emp,
        "schr_net_surv": schr_net_surv,
        "schr_net_diag": schr_net_diag,
    }


def eval_all(b: chess.Board, collect_vals=None):
    if b.is_checkmate():
        return {k: -1e9 for k in NAMES}
    if b.is_stalemate() or b.is_insufficient_material():
        return {k: 0.0 for k in NAMES}

    me = b.turn
    op = not me
    me_sqs, A_me, D_me, M_me = side_mats(b, me)
    op_sqs, A_op, D_op, M_op = side_mats(b, op)
    k_me = b.king(me)
    k_op = b.king(op)
    is_k_me = np.array([s == k_me for s in me_sqs])
    is_k_op = np.array([s == k_op for s in op_sqs])
    nk_me = ~is_k_me
    nk_op = ~is_k_op
    out = {}

    out["mat"] = (
        sum(MAT[b.piece_type_at(s)] for s in me_sqs)
        - sum(MAT[b.piece_type_at(s)] for s in op_sqs)
    )
    out["astra_v2"] = av.static(b)[4]

    # ---- Schrodinger negative-space suite ----
    out.update(schrodinger_eval(b, me_sqs, op_sqs, A_me, A_op, D_me, D_op, M_me, M_op, k_me, k_op))

    # ---- Refined no-king rscf_v2 (WITH and WITHOUT pawn pushes!) ----
    for tag, (Am, Ao, Dm, Do) in (("r", (A_me, A_op, D_me, D_op)),):
        mw = np.ones(len(me_sqs))
        mb = np.ones(len(op_sqs))
        # King is terminal boundary (infinite value = negligible conductance 0 in attack, OR tiny 1/100)
        # Wait: king CAN defend/capture undefended pieces, so give king mass = 1 in defense only?
        # Keep king as mass = max_piece (or 64 = board size, zero free param!) so it only captures FREE pieces!
        for step in range(1, 7):
            # Conductance = 1 / m (king treated as board-size 64: attacks only free squares/pieces!)
            mw_eff = np.where(is_k_me, 64.0, np.maximum(mw, 1.0))
            mb_eff = np.where(is_k_op, 64.0, np.maximum(mb, 1.0))
            gw = (1.0 / mw_eff) @ Dm
            gb = (1.0 / mb_eff) @ Do
            denom = gw + gb
            pw = np.divide(gw, denom, out=np.full(64, 0.5), where=denom > 0)
            pb = np.divide(gb, denom, out=np.full(64, 0.5), where=denom > 0)
            # Piece value = 1 + safe moves (NO king in readout!)
            cap_w = 1.0 + Am @ pw
            cap_b = 1.0 + Ao @ pb
            # Survival probability (exact reciprocal attacker resistance vs cap)
            r_att_w = np.divide(1.0, gb[me_sqs], out=np.full(len(me_sqs), 1e9), where=gb[me_sqs] > 0)
            r_att_b = np.divide(1.0, gw[op_sqs], out=np.full(len(op_sqs), 1e9), where=gw[op_sqs] > 0)
            sw = np.where(gw[me_sqs] > 0, np.minimum(1.0, r_att_w / cap_w), np.where(gb[me_sqs] > 0, 0.0, 1.0))
            sb = np.where(gb[op_sqs] > 0, np.minimum(1.0, r_att_b / cap_b), np.where(gw[op_sqs] > 0, 0.0, 1.0))
            sw = np.where(is_k_me, 1.0, sw)
            sb = np.where(is_k_op, 1.0, sb)
            # Escape-aware survival for side to move? No, pure symmetric first, then turn-aware!
            mw, mb = cap_w, cap_b
            if step in (1, 2, 3, 4, 6):
                # 1. Pure log-bits (no king!)
                out[f"nk_log_k{step}"] = float(
                    (sw[nk_me] * np.log1p(cap_w[nk_me])).sum() - (sb[nk_op] * np.log1p(cap_b[nk_op])).sum()
                )
                # 2. Pure raw-survival (no king!)
                out[f"nk_cap_k{step}"] = float(
                    (sw[nk_me] * cap_w[nk_me]).sum() - (sb[nk_op] * cap_b[nk_op]).sum()
                )
                # 3. Log-bits WITH turn-aware best capture (zero params: me hits op's best exposed piece!)
                if step == 4:
                    # Drop of each piece if captured: (1 - s) * log1p(cap)
                    lw = (1.0 - sw[nk_me]) * np.log1p(cap_w[nk_me])
                    lb = (1.0 - sb[nk_op]) * np.log1p(cap_b[nk_op])
                    # Me moves first: me gets best hit lb.max() + half remaining balance
                    out["nk_log_turn"] = float(
                        np.log1p(cap_w[nk_me]).sum() - np.log1p(cap_b[nk_op]).sum()
                        + (float(lb.max()) if len(lb) else 0.0)
                        - (float(np.sort(lw)[-2]) if len(lw) > 1 else 0.0)
                    )
                    # Also **rscf_bits_only**: pure sum log(cap) = entropy of safe options + piece count
                    out["nk_bits_no_sw"] = float(np.log1p(cap_w[nk_me]).sum() - np.log1p(cap_b[nk_op]).sum())
                    # **Exact pure reciprocal risk** with NO `+1` on cap (`cap_pure = Am @ pw`)!
                    # Test `log(1 + Am @ pw)` with `m = 1 + Am @ pw` vs **pure Shannon** `log2(1 + Am @ pw)`
                    # Also **negative space**: `nk_log_k4` + enemy king zone safety!
                    # King in check? Penalize exposed king neighbors via `gw/gb`!
                    kz_me = [k_me] + KING_ADJ[k_me]
                    kz_op = [k_op] + KING_ADJ[k_op]
                    k_safe = float(pw[kz_me].mean() - pb[kz_op].mean())
                    out["nk_log_ksafe"] = out["nk_log_k4"] + k_safe
                    # **EXACT** `mul_nor` analog for chess!
                    # Each piece's "survival" = sw; enemy piece "threat" = 1 - sb
                    # Log survival probability against ALL enemy threats: sum(log(sw))? No, clip at 0.05!
                    # Instead **rscf_logdet** with NO king and `sw`-weighted rows!
                    AW = (Am * np.sqrt(sw)[:, None])[nk_me]
                    AB = (Ao * np.sqrt(sb)[:, None])[nk_op]
                    out["nk_sw_logdet"] = float(
                        np.linalg.slogdet(np.eye(len(AW)) + AW @ AW.T)[1]
                        - np.linalg.slogdet(np.eye(len(AB)) + AB @ AB.T)[1]
                    )
                    if collect_vals is not None:
                        for i, s in enumerate(me_sqs):
                            collect_vals[b.piece_type_at(s)].append(float(math.log1p(cap_w[i])))
                        for i, s in enumerate(op_sqs):
                            collect_vals[b.piece_type_at(s)].append(float(math.log1p(cap_b[i])))

    # ---- Also FULL (with pawn pushes!) nk_log_k4 ----
    me_s, A_mf, D_mf, M_mf = side_mats_full(b, me)
    op_s, A_of, D_of, M_of = side_mats_full(b, op)
    mw = np.ones(len(me_s)); mb = np.ones(len(op_s))
    for step in range(1, 5):
        mw_eff = np.where(is_k_me, 64.0, np.maximum(mw, 1.0))
        mb_eff = np.where(is_k_op, 64.0, np.maximum(mb, 1.0))
        gw = (1.0 / mw_eff) @ D_mf
        gb = (1.0 / mb_eff) @ D_of
        denom = gw + gb
        pw = np.divide(gw, denom, out=np.full(64, 0.5), where=denom > 0)
        pb = np.divide(gb, denom, out=np.full(64, 0.5), where=denom > 0)
        cap_w = 1.0 + A_mf @ pw
        cap_b = 1.0 + A_of @ pb
        r_att_w = np.divide(1.0, gb[me_s], out=np.full(len(me_s), 1e9), where=gb[me_s] > 0)
        r_att_b = np.divide(1.0, gw[op_s], out=np.full(len(op_s), 1e9), where=gw[op_s] > 0)
        sw = np.where(gw[me_s] > 0, np.minimum(1.0, r_att_w / cap_w), np.where(gb[me_s] > 0, 0.0, 1.0))
        sb = np.where(gb[op_s] > 0, np.minimum(1.0, r_att_b / cap_b), np.where(gw[op_s] > 0, 0.0, 1.0))
        sw = np.where(is_k_me, 1.0, sw)
        sb = np.where(is_k_op, 1.0, sb)
        mw, mb = cap_w, cap_b
    out["nkf_log_k4"] = float(
        (sw[nk_me] * np.log1p(cap_w[nk_me])).sum() - (sb[nk_op] * np.log1p(cap_b[nk_op])).sum()
    )
    # Also pawn-push Schrodinger (using M_mf, M_of)!
    out["schr_full_ld"] = schrodinger_eval(b, me_s, op_s, A_mf, A_of, D_mf, D_of, M_mf, M_of, k_me, k_op)["ld_screen"]
    out["schr_full_rw"] = schrodinger_eval(b, me_s, op_s, A_mf, A_of, D_mf, D_of, M_mf, M_of, k_me, k_op)["schr_rw_surv"]

    # ---- **BONUS**: Pure **Geometric** Piece Value *inside* Exact Survival (no king, ZERO piece types) ----
    # Wait: what happens if piece mass = **sw * log1p(cap)** feedback INTO conductance `G = 1 / (1 + log1p(cap))`?!
    # AND **exact alternating** `me` then `op` with `nk_log`!
    mw = np.ones(len(me_sqs)); mb = np.ones(len(op_sqs))
    for step in range(1, 5):
        mw_eff = np.where(is_k_me, 64.0, np.maximum(mw, 1.0))
        mb_eff = np.where(is_k_op, 64.0, np.maximum(mb, 1.0))
        gw = (1.0 / mw_eff) @ D_me
        gb = (1.0 / mb_eff) @ D_op
        denom = gw + gb
        pw = np.divide(gw, denom, out=np.full(64, 0.5), where=denom > 0)
        pb = np.divide(gb, denom, out=np.full(64, 0.5), where=denom > 0)
        cap_w = 1.0 + A_me @ pw
        cap_b = 1.0 + A_op @ pb
        r_att_w = np.divide(1.0, gb[me_sqs], out=np.full(len(me_sqs), 1e9), where=gb[me_sqs] > 0)
        r_att_b = np.divide(1.0, gw[op_sqs], out=np.full(len(op_sqs), 1e9), where=gw[op_sqs] > 0)
        sw = np.where(gw[me_sqs] > 0, np.minimum(1.0, r_att_w / cap_w), np.where(gb[me_sqs] > 0, 0.0, 1.0))
        sb = np.where(gb[op_sqs] > 0, np.minimum(1.0, r_att_b / cap_b), np.where(gw[op_sqs] > 0, 0.0, 1.0))
        # Feedback: surviving pieces keep their mass, threatened pieces lose conductance!
        mw = np.where(is_k_me, 64.0, cap_w)
        mb = np.where(is_k_op, 64.0, cap_b)
        # Note: scale conductance by sw (dead piece stops defending!)
        gw_fb = (sw / np.maximum(mw, 1.0)) @ D_me
        gb_fb = (sb / np.maximum(mb, 1.0)) @ D_op
        r_w2 = np.divide(1.0, gb_fb[me_sqs], out=np.full(len(me_sqs), 1e9), where=gb_fb[me_sqs] > 0)
        r_b2 = np.divide(1.0, gw_fb[op_sqs], out=np.full(len(op_sqs), 1e9), where=gw_fb[op_sqs] > 0)
        sw2 = np.where(gw_fb[me_sqs] > 0, np.minimum(1.0, r_w2 / cap_w), np.where(gb_fb[me_sqs] > 0, 0.0, 1.0))
        sb2 = np.where(gb_fb[op_sqs] > 0, np.minimum(1.0, r_b2 / cap_b), np.where(gw_fb[op_sqs] > 0, 0.0, 1.0))
    out["nk_fb_log"] = float(
        (sw2[nk_me] * np.log1p(cap_w[nk_me])).sum() - (sb2[nk_op] * np.log1p(cap_b[nk_op])).sum()
    )

    return out


NAMES = [
    "mat", "astra_v2",
    "ld_screen", "ld_raw", "schr_net_ld", "schr_tot", "schr_emp",
    "schr_gs", "schr_fe", "schr_surv", "schr_diag", "schr_king",
    "schr_rw_surv", "schr_rwn_surv", "schr_rw_log", "schr_u_emp",
    "schr_net_surv", "schr_net_diag",
    "schr_full_ld", "schr_full_rw",
    "nk_log_k1", "nk_log_k2", "nk_log_k3", "nk_log_k4", "nk_log_k6",
    "nk_cap_k1", "nk_cap_k2", "nk_cap_k3", "nk_cap_k4", "nk_cap_k6",
    "nk_log_turn", "nk_bits_no_sw", "nk_log_ksafe", "nk_sw_logdet",
    "nkf_log_k4", "nk_fb_log",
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
    print("\nEmergent piece values (log1p(cap), ratio to pawn):")
    mp = np.mean(pvals[chess.PAWN])
    for pt, nm in ((1, "P"), (2, "N"), (3, "B"), (4, "R"), (5, "Q")):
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

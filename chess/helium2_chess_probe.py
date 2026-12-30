"""Helium 2 chess probe:
1. RSCF loop sweep k=1,2,3,4,8,16 (does B2 hold on chess?)
2. Split-complex Cl(1,1) rapidity normalization sigmoid(alpha*(gw-gb))
3. Hodge-Dirac resolvent and Perron singular value on piece-square attack graph
4. Zero-param promotion-line product (exact analogue of mul_k on winning lines)
5. RSCF + emergent-m reply-chain admittance (unifying Helium h16 & Astra v4)
6. Two-hop king-zone pressure (attacking squares that attack the enemy king)
All tested on fens.txt (2000) and holdout data.txt[2000:4000] (2000).
"""
import math
import sys
import time
from itertools import islice
from pathlib import Path

import chess
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import astra_vacancy as av

KING_ADJ = [
    [(r + dr) * 8 + (f + df)
     for dr in (-1, 0, 1) for df in (-1, 0, 1)
     if (dr or df) and 0 <= r + dr < 8 and 0 <= f + df < 8]
    for sq in range(64)
    for r, f in [divmod(sq, 8)]
]

# Precompute board-averaged mf_deg table [n_occ][pt]
_MF_TAB = {}
def mf_avg_table(n_occ: int):
    if n_occ in _MF_TAB:
        return _MF_TAB[n_occ]
    q = [math.comb(64 - n_occ, k) / math.comb(63, k) for k in range(7)]
    tab = [0.0, 1.75, 5.25, 0.0, 0.0, 0.0, 64.0]
    for pt in (chess.BISHOP, chess.ROOK, chess.QUEEN):
        dirs = ()
        if pt in (chess.BISHOP, chess.QUEEN):
            dirs += ((1, 1), (1, -1), (-1, 1), (-1, -1))
        if pt in (chess.ROOK, chess.QUEEN):
            dirs += ((1, 0), (-1, 0), (0, 1), (0, -1))
        tot = 0.0
        for sq in range(64):
            r0, f0 = divmod(sq, 8)
            for dr, df in dirs:
                d = 1
                r, f = r0 + dr, f0 + df
                while 0 <= r < 8 and 0 <= f < 8:
                    tot += q[d - 1]
                    d += 1
                    r += dr
                    f += df
        tab[pt] = tot / 64.0
    _MF_TAB[n_occ] = tab
    return tab


def bb_to_list(bb: int):
    out = []
    while bb:
        lsb = bb & -bb
        out.append(lsb.bit_length() - 1)
        bb ^= lsb
    return out


def eval_board(b: chess.Board):
    if b.is_checkmate():
        return {k: -1e6 for k in NAMES}
    if b.is_stalemate() or b.is_insufficient_material():
        return {k: 0.0 for k in NAMES}

    me = b.turn
    op = not me
    occ = b.occupied
    n_occ = occ.bit_count()
    tab = mf_avg_table(n_occ)
    # Build side data
    data = []
    for side in (me, op):
        occ_c = b.occupied_co[side]
        sqs = bb_to_list(occ_c)
        pts = [b.piece_type_at(s) for s in sqs]
        is_k = [pt == chess.KING for pt in pts]
        D = []
        A = []
        c0 = []
        for s, pt in zip(sqs, pts):
            if pt == chess.PAWN:
                att = chess.BB_PAWN_ATTACKS[side][s]
            else:
                att = b.attacks_mask(s)
            D.append(bb_to_list(att))
            A.append(bb_to_list(att & ~occ_c))
            c0.append(tab[pt])
        ksq = b.king(side)
        data.append((sqs, pts, is_k, D, A, c0, ksq))

    out = {}
    # Reference: material
    MAT = (0, 1, 3, 3, 5, 9, 0)
    out["mat"] = sum(MAT[pt] for pt in data[0][1]) - sum(MAT[pt] for pt in data[1][1])

    # Helper to run RSCF for k=1..16
    def run_rscf(rapidity=False, record_ks=()):
        m = [list(data[0][5]), list(data[1][5])]
        res = {}
        for it in range(1, 17):
            g = [[0.0] * 64, [0.0] * 64]
            touched = set()
            for side in (0, 1):
                _, _, is_k, D, _, _, _ = data[side]
                for i in range(len(is_k)):
                    meff = 64.0 if is_k[i] else max(m[side][i], 0.5)
                    cond = 1.0 / meff
                    for sq in D[i]:
                        g[side][sq] += cond
                        touched.add(sq)
            p = [[0.5] * 64, [0.5] * 64]
            for sq in touched:
                g0, g1 = g[0][sq], g[1][sq]
                if rapidity:
                    d = max(-20.0, min(20.0, 2.0 * (g0 - g1)))
                    p0 = 1.0 / (1.0 + math.exp(-d))
                else:
                    den = g0 + g1
                    p0 = g0 / den if den > 0 else 0.5
                p[0][sq] = p0
                p[1][sq] = 1.0 - p0
            if it in record_ks:
                # compute final g using updated m? first update m, then compute sw/ksafe
                pass
            for side in (0, 1):
                _, _, is_k, _, A, c0, _ = data[side]
                for i in range(len(is_k)):
                    if is_k[i]:
                        continue
                    mob = sum(p[side][sq] for sq in A[i])
                    m[side][i] = c0[i] + math.log1p(mob)
            if it in record_ks:
                # recompute g from current m for sw (matching helium_eval.h)
                g2 = [[0.0] * 64, [0.0] * 64]
                t2 = set()
                for side in (0, 1):
                    _, _, is_k, D, _, _, _ = data[side]
                    for i in range(len(is_k)):
                        meff = 64.0 if is_k[i] else max(m[side][i], 0.5)
                        cond = 1.0 / meff
                        for sq in D[i]:
                            g2[side][sq] += cond
                            t2.add(sq)
                p2 = [[0.5] * 64, [0.5] * 64]
                for sq in t2:
                    g0, g1 = g2[0][sq], g2[1][sq]
                    if rapidity:
                        d = max(-20.0, min(20.0, 2.0 * (g0 - g1)))
                        p0 = 1.0 / (1.0 + math.exp(-d))
                    else:
                        den = g0 + g1
                        p0 = g0 / den if den > 0 else 0.5
                    p2[0][sq] = p0
                    p2[1][sq] = 1.0 - p0
                # k_safe
                kz = [0.0, 0.0]
                for side in (0, 1):
                    ksq = data[side][6]
                    adj = KING_ADJ[ksq]
                    kz[side] = sum(p2[side][sq] for sq in adj) / len(adj)
                ksafe = kz[0] - kz[1]
                # sum m (nosw) and sum sw*m (sym)
                nosw = 0.0
                sym = 0.0
                for side in (0, 1):
                    sgn = 1.0 if side == 0 else -1.0
                    opp = 1 - side
                    sqs, pts, is_k, _, _, _, _ = data[side]
                    for i in range(len(is_k)):
                        if is_k[i]:
                            continue
                        val = m[side][i]
                        nosw += sgn * val
                        sq = sqs[i]
                        gd, ga = g2[side][sq], g2[opp][sq]
                        if gd > 0 and ga > 0:
                            sw = min(1.0, (1.0 / ga) / max(val, 1e-9))
                        elif ga > 0:
                            sw = 0.0
                        else:
                            sw = 1.0
                        sym += sgn * sw * val
                res[it] = (nosw + ksafe, sym + ksafe, m, g2, p2, ksafe)
        return res

    r_std = run_rscf(rapidity=False, record_ks=(1, 2, 3, 4, 8, 16))
    for k in (1, 2, 3, 4, 8, 16):
        out[f"h17_k{k}"] = r_std[k][0]
        out[f"h16_k{k}"] = r_std[k][1]

    r_cl = run_rscf(rapidity=True, record_ks=(3, 4, 8))
    for k in (3, 4, 8):
        out[f"cl11_h16_k{k}"] = r_cl[k][1]
        out[f"cl11_h17_k{k}"] = r_cl[k][0]

    # Use converged k=3 state (m, g, p, ksafe) for extension tests
    _, sym3, m3, g3, p3, ksafe3 = r_std[3]

    # Extension A: Zero-param pawn promotion line (exact analogue of mul_k!)
    # For each pawn, multiply p_side(sq) along squares ahead to promotion rank;
    # bonus = prob * (c0[Q] - c0[P])! (Wait: also test unblocked vs enemy-pawn-free)
    dq = tab[chess.QUEEN] - tab[chess.PAWN]
    promo = 0.0
    promo_block = 0.0
    for side in (0, 1):
        col = me if side == 0 else op
        sgn = 1.0 if side == 0 else -1.0
        dr = 1 if col == chess.WHITE else -1
        target_r = 7 if col == chess.WHITE else 0
        opp_pawns = b.pieces_mask(chess.PAWN, not col)
        sqs, pts, _, _, _, _, _ = data[side]
        for s, pt in zip(sqs, pts):
            if pt != chess.PAWN:
                continue
            r, f = divmod(s, 8)
            prob = 1.0
            prob_b = 1.0
            rr = r + dr
            while 0 <= rr < 8:
                sq_ahead = rr * 8 + f
                # If blocked by own or enemy piece, factor drops
                pc = b.piece_at(sq_ahead)
                ps = p3[side][sq_ahead]
                # For unattacked empty square, p3 is 0.5 -> wait! 0.5^5 shrinks fast, 0.5^1 = 0.5!
                prob *= ps
                if pc is not None:
                    prob_b *= 0.25 if pc.color == col else 0.0
                else:
                    # Also penalize if enemy pawn controls this square
                    prob_b *= ps
                rr += dr
            promo += sgn * dq * prob
            promo_block += sgn * dq * prob_b
    out["h16_promo"] = sym3 + promo
    out["h16_promo_blk"] = sym3 + promo_block

    # Extension B: 2-hop king-zone pressure (attackers of squares adjacent to enemy king)
    kz2 = [0.0, 0.0]
    for side in (0, 1):
        opp = 1 - side
        oks = data[opp][6]
        adj = set(KING_ADJ[oks])
        # Direct p[side] on adj + average p[side] on squares that attack adj (in D)
        direct = sum(p3[side][sq] for sq in adj) / len(adj)
        # Sources: squares occupied by side pieces whose D intersects adj -> weight by p[side]
        in_adj = 0.0
        for i, d_list in enumerate(data[side][3]):
            hit = sum(1 for sq in d_list if sq in adj)
            if hit:
                # 1-hop to adj weighted by how well defended/safe the attacking square is
                in_adj += p3[side][data[side][0][i]] * (hit / max(len(d_list), 1))
        kz2[side] = direct + in_adj
    out["h16_kz2"] = sym3 + (kz2[0] - kz2[1])

    # Extension C: RSCF-weighted reply-chain admittance on attacked pieces (NO hardcoded piece values!)
    # Replace Astra v4's static gain[t]=2^c with emergent m3[side][i] survival:
    # For each occupied square occupied by piece i of side, run exact continued fraction using 1/m of attackers!
    def cf_exchange(sq, occ_mask, mover_col, depth):
        # Compute best capture value using emergent m values (piece_m map)
        if depth == 0:
            return 0.0
        atts = b.attackers_mask(mover_col, sq) & occ_mask
        if not atts:
            return 0.0
        # Wait: exact soft admittance branch using emergent m3!
        acc = 0.0
        for frm in bb_to_list(atts):
            mv = piece_m[frm]
            rest = occ_mask ^ (1 << frm)
            opp_atts = b.attackers_mask(not mover_col, sq) & rest
            if not opp_atts:
                acc += 1.0
            elif mv < 60.0:  # not king
                # Note: gain = mv (not 2^mv, or exp(mv/scale)? test exp(mv/2) vs mv!)
                acc += 1.0 / (1.0 + math.exp(0.5 * mv) * cf_branch(sq, rest, not mover_col, opp_atts, depth - 1))
        return acc

    def cf_branch(sq, occ_mask, col, live, depth):
        if depth <= 0 or not live:
            return 0.0
        if depth == 1:
            return float(live.bit_count())
        acc = 0.0
        for frm in bb_to_list(live):
            mv = piece_m[frm]
            rest = occ_mask ^ (1 << frm)
            opp_atts = b.attackers_mask(not col, sq) & rest
            if not opp_atts:
                acc += 1.0
            elif mv < 60.0:
                acc += 1.0 / (1.0 + math.exp(0.5 * mv) * cf_branch(sq, rest, not col, opp_atts, depth - 1))
        return acc

    piece_m = {}
    for side in (0, 1):
        sqs, _, is_k, _, _, _, _ = data[side]
        for i, s in enumerate(sqs):
            piece_m[s] = 64.0 if is_k[i] else max(m3[side][i], 0.5)
    # Re-score each non-king piece's survival via continued-fraction admittance!
    cf_val = 0.0
    for side in (0, 1):
        col = me if side == 0 else op
        opp_col = not col
        sgn = 1.0 if side == 0 else -1.0
        sqs, _, is_k, _, _, _, _ = data[side]
        for i, s in enumerate(sqs):
            if is_k[i]:
                continue
            val = m3[side][i]
            opp_atts = b.attackers_mask(opp_col, s) & occ
            if not opp_atts:
                surv = 1.0
            else:
                br = cf_branch(s, occ, opp_col, opp_atts, 4)
                surv = 1.0 / (1.0 + br)
            cf_val += sgn * surv * val
    out["rscf_cf4_ks"] = cf_val + ksafe3

    # Extension D: Hodge-Dirac resolvent and Perron singular value on piece->square incidence!
    # Pure attack incidence weighted by 1/sqrt(m) vs raw 1
    def spectral_ops(side):
        sqs, _, is_k, D, _, _, _ = data[side]
        nP = len(sqs)
        if nP == 0:
            return 0.0, 0.0
        M = np.zeros((nP, 64), dtype=np.float64)
        for i in range(nP):
            if is_k[i]:
                continue
            for sq in D[i]:
                M[i, sq] = 1.0
        # Normalized by sqrt(deg) for Perron
        sv = np.linalg.svd(M, compute_uv=False)
        perron = float(sv[0]) if len(sv) else 0.0
        # Dirac/Yukawa resolvent 1^T (I + M M^T)^{-1} 1 (wait: use raw M -> larger degree = smaller resolvent, so use trace(M M^T (I + M M^T)^{-1})!)
        yuk = float(np.sum((sv * sv) / (1.0 + sv * sv)))
        return perron, yuk

    pw, yw = spectral_ops(0)
    pb, yb = spectral_ops(1)
    out["dirac_yuk_att"] = yw - yb
    out["perron_att"] = pw - pb

    return out


NAMES = [
    "mat",
    "h17_k1", "h17_k2", "h17_k3", "h17_k4", "h17_k8", "h17_k16",
    "h16_k1", "h16_k2", "h16_k3", "h16_k4", "h16_k8", "h16_k16",
    "cl11_h16_k3", "cl11_h16_k4", "cl11_h16_k8",
    "cl11_h17_k3", "cl11_h17_k4", "cl11_h17_k8",
    "h16_promo", "h16_promo_blk", "h16_kz2", "rscf_cf4_ks",
    "dirac_yuk_att", "perron_att",
]


def load_rows(path, skip=0, limit=2000):
    rows = []
    with open(path) as f:
        for line in islice(f, skip, skip + limit):
            parts = line.strip().split()
            fen = " ".join(parts[:4])
            # Match helium_probe5 format
            rows.append((line.strip().split("\t") if "\t" in line else None, line.strip()))
    return rows


def run_split(label, fens_cps):
    t0 = time.perf_counter()
    sign_ok = {k: 0 for k in NAMES}
    n_sign = 0
    hit_ok = {k: 0 for k in NAMES}
    qhit_ok = {k: 0 for k in NAMES}
    n_hit = 0
    n_q = 0
    for fen, cp, best_uci in fens_cps:
        b = chess.Board(fen)
        cur = eval_board(b)
        if abs(cp) > 50:
            n_sign += 1
            for k in NAMES:
                if (cur[k] > 0) == (cp > 0):
                    sign_ok[k] += 1
        if best_uci:
            bm = chess.Move.from_uci(best_uci)
            quiet = (not b.is_capture(bm)) and (bm.promotion is None)
            n_hit += 1
            if quiet:
                n_q += 1
            best_vals = {k: -1e18 for k in NAMES}
            best_m = {k: None for k in NAMES}
            for mv in b.legal_moves:
                b.push(mv)
                r = eval_board(b)
                b.pop()
                for k in NAMES:
                    v = -r[k]
                    if v > best_vals[k]:
                        best_vals[k] = v
                        best_m[k] = mv
            for k in NAMES:
                if best_m[k] == bm:
                    hit_ok[k] += 1
                    if quiet:
                        qhit_ok[k] += 1
    dt = time.perf_counter() - t0
    print(f"\n=== {label} (n={len(fens_cps)}, sign_n={n_sign}, q_n={n_q}, {dt:.1f}s) ===")
    print(f"{'name':18s} {'sign%':>8s} {'hit%':>8s} {'qhit%':>8s}")
    for k in NAMES:
        print(f"{k:18s} {100*sign_ok[k]/max(n_sign,1):7.2f}% {100*hit_ok[k]/max(n_hit,1):7.2f}% {100*qhit_ok[k]/max(n_q,1):7.2f}%")


def parse_file(path, skip=0, limit=500):
    items = []
    with open(path) as f:
        for line in islice(f, skip, skip + limit):
            parts = line.strip().split(";")
            if len(parts) >= 3:
                items.append((parts[0].strip(), float(parts[1]), parts[2].strip()))
            elif len(parts) == 2:
                items.append((parts[0].strip(), float(parts[1]), None))
    return items


if __name__ == "__main__":
    p_data = Path(__file__).resolve().parent / "data.txt"
    p_fens = Path(__file__).resolve().parent / "fens.txt"
    # Quick format peek handled inside parse_file; run 500 holdout + 500 test for speed
    test_items = parse_file(p_fens, 0, 500)
    hold_items = parse_file(p_data, 2000, 500)
    if not test_items:
        test_items = parse_file(p_data, 0, 500)
    run_split("TEST fens[0:500]", test_items)
    run_split("HOLDOUT data[2000:2500]", hold_items)

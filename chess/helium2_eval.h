// SPDX-License-Identifier: GPL-3.0-or-later
// Helium 2 zero-parameter evaluators combining RSCF, Cl(1,1) rapidity normalization,
// promotion-line completion product, and dimensionless self-consistent ladder conductance (RSCF-CF).
#pragma once
#include "helium_eval.h"
#include "astra4_power.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace Helium2 {
using namespace Stockfish;
using namespace Stockfish::Attacks;

inline double king_adj_avg(Square ksq, const double p[64]) {
    int r0 = int(rank_of(ksq)), f0 = int(file_of(ksq));
    double s = 0.0;
    int c = 0;
    for (int dr = -1; dr <= 1; ++dr) {
        for (int df = -1; df <= 1; ++df) {
            if (!dr && !df) continue;
            int r = r0 + dr, f = f0 + df;
            if (r >= 0 && r < 8 && f >= 0 && f < 8) {
                s += p[r * 8 + f];
                ++c;
            }
        }
    }
    return c ? s / c : 0.5;
}

// Dimensionless RSCF continued-fraction branch:
// At depth 1: returns sum_{j in col, j->sq} 1/m_j (exact RSCF parallel conductance!)
// At depth n>1: admit_j = (1/m_j) / (1 + m_j * branch(sq, rest, ~col, opp, n-1))
inline double cf_dimless(const Position& b, Square sq, Bitboard occ, Color col,
                         Bitboard live, const double piece_m[64], int n) {
    if (n <= 0 || !live) return 0.0;
    if (n == 1) {
        double acc = 0.0;
        while (live) {
            Square frm = pop_lsb(live);
            acc += 1.0 / piece_m[frm];
        }
        return acc;
    }
    double acc = 0.0;
    while (live) {
        Square frm = pop_lsb(live);
        double mj = piece_m[frm];
        Bitboard rest = occ ^ square_bb(frm);
        Bitboard opp = b.attackers_to(sq, rest) & rest & b.pieces(~col);
        if (!opp) {
            acc += 1.0 / mj;
        } else if (mj < 60.0) {
            double br = cf_dimless(b, sq, rest, ~col, opp, piece_m, n - 1);
            acc += (1.0 / mj) / (1.0 + mj * br);
        }
    }
    return acc;
}

// Same continued fraction but using exp(0.5 * m) gain (closer to Astra v4's 2^c scale!)
inline double cf_exp(const Position& b, Square sq, Bitboard occ, Color col,
                     Bitboard live, const double piece_m[64], int n) {
    if (n <= 0 || !live) return 0.0;
    if (n == 1) return double(popcount(live));
    double acc = 0.0;
    while (live) {
        Square frm = pop_lsb(live);
        double mj = piece_m[frm];
        Bitboard rest = occ ^ square_bb(frm);
        Bitboard opp = b.attackers_to(sq, rest) & rest & b.pieces(~col);
        if (!opp) {
            acc += 1.0;
        } else if (mj < 60.0) {
            double br = cf_exp(b, sq, rest, ~col, opp, piece_m, n - 1);
            acc += 1.0 / (1.0 + std::exp(0.5 * mj) * br);
        }
    }
    return acc;
}

// modes:
//   100: cl11_h16 (RSCF sym + k_safe, p0 = sigmoid(2*(g0 - g1)))
//   101: cl11_h17 (RSCF nosw + k_safe, p0 = sigmoid(2*(g0 - g1)))
//   102: h16_promo (h16 + pawn-to-promotion winning-line product * (c0[Q]-c0[P]))
//   103: rscf_cf4_dimless (RSCF emergent m_i + dimensionless continued-fraction survival + k_safe)
//   104: rscf_cf4_exp (RSCF emergent m_i + exp(0.5*m) continued-fraction survival + k_safe)
//   105: rscf_cf4_dimless_promo (103 + promotion line product)
//   106: h16_emean_avg (50/50 normalized blend of h16 and emean — test complementarity!)
//   107: cl11_h16_promo (100 + promotion line product)
//   108: h16_cf_mid (h16 emergent m_i used inside emean's full-board rest-frame admittance!)
//   109: h17_promo (h17 + promotion line product)
inline double evaluate(const Position& b, int mode) {
    if (mode == 106) {
        double h = Helium::evaluate(b, 16) / 2.4;
        double e = Power4::evaluate(b, 53);
        return 0.5 * (h + e);
    }
    const bool rapidity = (mode == 100 || mode == 101 || mode == 107);
    const bool nosw = (mode == 101 || mode == 109);
    const bool use_promo = (mode == 102 || mode == 105 || mode == 107 || mode == 109);
    const bool use_cf_dim = (mode == 103 || mode == 105);
    const bool use_cf_exp = (mode == 104);
    const bool use_cf_mid = (mode == 108);

    const Bitboard occ = b.pieces();
    const int n_occ = popcount(occ);
    const double* tab = Helium::mf_deg_avg_table(n_occ);
    const Color me = b.side_to_move(), op = ~me;

    int cnt[2] = {0, 0};
    Square sqs[2][16];
    PieceType pts[2][16];
    bool is_k[2][16];
    Bitboard D[2][16], A[2][16];
    double c0[2][16], m[2][16];
    Square ksq[2];
    for (int side = 0; side < 2; ++side) {
        Color c = side ? op : me;
        Bitboard occ_c = b.pieces(c);
        ksq[side] = b.square<KING>(c);
        for (Bitboard bb = occ_c; bb;) {
            Square s = pop_lsb(bb);
            PieceType pt = type_of(b.piece_on(s));
            Bitboard att = (pt == PAWN) ? attacks_bb(PAWN, s, c) : attacks_bb(pt, s, occ);
            int i = cnt[side]++;
            sqs[side][i] = s;
            pts[side][i] = pt;
            is_k[side][i] = (pt == KING);
            D[side][i] = att;
            A[side][i] = att & ~occ_c;
            c0[side][i] = tab[pt];
            m[side][i] = tab[pt];
        }
    }

    double g[2][64], p[2][64];
    for (int it = 0; it <= 3; ++it) {
        std::memset(g, 0, sizeof g);
        Bitboard touched = 0;
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < cnt[side]; ++i) {
                double meff = is_k[side][i] ? 64.0 : std::max(m[side][i], 0.5);
                double cond = 1.0 / meff;
                touched |= D[side][i];
                for (Bitboard bb = D[side][i]; bb;) g[side][pop_lsb(bb)] += cond;
            }
        }
        for (int sq = 0; sq < 64; ++sq) { p[0][sq] = 0.5; p[1][sq] = 0.5; }
        for (Bitboard tb = touched; tb;) {
            int sq = int(pop_lsb(tb));
            double g0 = g[0][sq], g1 = g[1][sq];
            double p0;
            if (rapidity) {
                double d = std::clamp(2.0 * (g0 - g1), -20.0, 20.0);
                p0 = 1.0 / (1.0 + std::exp(-d));
            } else {
                double den = g0 + g1;
                p0 = (den > 0.0) ? (g0 / den) : 0.5;
            }
            p[0][sq] = p0;
            p[1][sq] = 1.0 - p0;
        }
        if (it == 3) break;
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < cnt[side]; ++i) {
                if (is_k[side][i]) continue;
                double mob = 0.0;
                for (Bitboard bb = A[side][i]; bb;) mob += p[side][pop_lsb(bb)];
                m[side][i] = c0[side][i] + std::log1p(mob);
            }
        }
    }

    if (use_cf_mid) {
        // Use emergent RSCF masses inside Astra4's full-board rest-frame admittance!
        // Zero hardcoded gain table, zero static cost table!
        double pm[64]{};
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < cnt[side]; ++i)
                pm[sqs[side][i]] = is_k[side][i] ? 64.0 : std::max(m[side][i], 0.5);
        double total = 0.0, cap[2] = {1.0, 1.0};
        for (int side = 0; side < 2; ++side) {
            Color c = side ? op : me;
            double sgn = side ? -1.0 : 1.0;
            for (int i = 0; i < cnt[side]; ++i) {
                double mj = pm[sqs[side][i]];
                double u = 1.0;
                for (Bitboard bb = A[side][i] & ~b.pieces(KING); bb;) {
                    Square x = pop_lsb(bb);
                    Bitboard rest = occ ^ square_bb(sqs[side][i]);
                    Bitboard opp = b.attackers_to(x, rest) & rest & b.pieces(~c);
                    double v = 1.0 / mj;
                    if (opp) {
                        if (is_k[side][i]) v = 0.0;
                        else {
                            double br = cf_dimless(b, x, rest, ~c, opp, pm, 3);
                            v = (1.0 / mj) / (1.0 + mj * br);
                        }
                    }
                    if (b.empty(x)) u += v;
                    else cap[side] += pm[x] * v;
                }
                total += sgn * (m[side][i] + std::log2(u));
            }
        }
        return (total + 0.5 * (std::log2(cap[0]) - std::log2(cap[1]))) / 2.4;
    }

    double piece_m[64]{};
    if (use_cf_dim || use_cf_exp) {
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < cnt[side]; ++i)
                piece_m[sqs[side][i]] = is_k[side][i] ? 64.0 : std::max(m[side][i], 0.5);
    }

    double total = 0.0;
    for (int side = 0; side < 2; ++side) {
        Color c = side ? op : me;
        Color opp_c = ~c;
        int opp = 1 - side;
        double sgn = side ? -1.0 : 1.0;
        for (int i = 0; i < cnt[side]; ++i) {
            if (is_k[side][i]) continue;
            double val = m[side][i];
            if (use_cf_dim || use_cf_exp) {
                Square sq = sqs[side][i];
                Bitboard opp_atts = b.attackers_to(sq, occ) & occ & b.pieces(opp_c);
                double sw = 1.0;
                if (opp_atts) {
                    if (use_cf_dim) {
                        double br = cf_dimless(b, sq, occ, opp_c, opp_atts, piece_m, 4);
                        sw = 1.0 / (1.0 + val * br);
                    } else {
                        double br = cf_exp(b, sq, occ, opp_c, opp_atts, piece_m, 4);
                        sw = 1.0 / (1.0 + br);
                    }
                }
                val *= sw;
            } else if (!nosw) {
                Square sq = sqs[side][i];
                double gd = g[side][sq], ga = g[opp][sq];
                double sw = 1.0;
                if (gd > 0.0) {
                    if (ga > 0.0) sw = std::min(1.0, (1.0 / ga) / std::max(val, 1e-9));
                } else if (ga > 0.0) {
                    sw = 0.0;
                }
                val *= sw;
            }
            total += sgn * val;
        }
    }

    double ksafe = king_adj_avg(ksq[0], p[0]) - king_adj_avg(ksq[1], p[1]);
    double promo = 0.0;
    if (use_promo) {
        double dq = tab[QUEEN] - tab[PAWN];
        for (int side = 0; side < 2; ++side) {
            Color c = side ? op : me;
            double sgn = side ? -1.0 : 1.0;
            int dr = (c == WHITE) ? 1 : -1;
            for (int i = 0; i < cnt[side]; ++i) {
                if (pts[side][i] != PAWN) continue;
                int r = int(rank_of(sqs[side][i])) + dr;
                int f = int(file_of(sqs[side][i]));
                double prob = 1.0;
                while (r >= 0 && r < 8) {
                    prob *= p[side][r * 8 + f];
                    r += dr;
                }
                promo += sgn * dq * prob;
            }
        }
    }
    return (total + ksafe + promo) / 2.4;
}

} // namespace Helium2

// SPDX-License-Identifier: GPL-3.0-or-later
// Helium zero-parameter reciprocal-conductance self-consistent field (RSCF) evaluators.
// Zero fitted piece values, zero chess-specific positional heuristics.
#pragma once
#include "v3_field.h"
#include <array>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace Helium {
using namespace Stockfish;
using namespace Stockfish::Attacks;

inline double binom(int n, int k) {
    if (k < 0 || k > n) return 0.0;
    double r = 1.0;
    for (int i = 1; i <= k; ++i) r = r * (n - k + i) / i;
    return r;
}

inline double mf_deg_for_sq(const Position& b, Color c, Square s, const double q[7]) {
    PieceType pt = type_of(b.piece_on(s));
    if (pt == PAWN) return double(popcount(attacks_bb(PAWN, s, c)));
    if (pt == KNIGHT) return double(popcount(attacks_bb(KNIGHT, s, Bitboard(0))));
    if (pt == KING) return 64.0;
    int r0 = int(rank_of(s)), f0 = int(file_of(s));
    double tot = 0.0;
    auto walk = [&](int dr, int df) {
        int d = 1, r = r0 + dr, f = f0 + df;
        while (r >= 0 && r < 8 && f >= 0 && f < 8) {
            tot += q[d - 1];
            ++d; r += dr; f += df;
        }
    };
    if (pt == BISHOP || pt == QUEEN) { walk(1,1); walk(1,-1); walk(-1,1); walk(-1,-1); }
    if (pt == ROOK || pt == QUEEN)   { walk(1,0); walk(-1,0); walk(0,1);  walk(0,-1); }
    return tot;
}

struct SideData {
    int n = 0;
    Square sqs[16];
    bool is_k[16];
    Bitboard D[16]; // all attacks (incl own defense)
    Bitboard A[16]; // non-friendly targets
    double init_m[16];
    Square ksq = SQ_A1;
};

inline double mf_deg_avg(PieceType pt, const double q[7]) {
    if (pt == PAWN) return 1.75; // 6/8*2 + 2/8*1 exact avg over board
    if (pt == KNIGHT) return 5.25; // 336/64 exact avg over board
    if (pt == KING) return 64.0;
    double tot = 0.0;
    for (int sq = 0; sq < 64; ++sq) {
        int r0 = sq >> 3, f0 = sq & 7;
        auto walk = [&](int dr, int df) {
            int d = 1, r = r0 + dr, f = f0 + df;
            while (r >= 0 && r < 8 && f >= 0 && f < 8) {
                tot += q[d - 1];
                ++d; r += dr; f += df;
            }
        };
        if (pt == BISHOP || pt == QUEEN) { walk(1,1); walk(1,-1); walk(-1,1); walk(-1,-1); }
        if (pt == ROOK || pt == QUEEN)   { walk(1,0); walk(-1,0); walk(0,1);  walk(0,-1); }
    }
    return tot / 64.0;
}

inline const double* mf_deg_avg_table(int n_occ) {
    static double tab[65][7];
    static bool ready = false;
    if (!ready) {
        for (int n = 0; n <= 64; ++n) {
            double q[7];
            for (int k = 0; k < 7; ++k) q[k] = binom(64 - n, k) / binom(63, k);
            for (int pt = PAWN; pt <= KING; ++pt) tab[n][pt] = mf_deg_avg(PieceType(pt), q);
        }
        ready = true;
    }
    return tab[n_occ];
}

inline void fill_side(const Position& b, Color c, const double q[7], bool use_mf, bool avg_mf, int n_occ, SideData& out) {
    Bitboard occ_c = b.pieces(c);
    Bitboard occ_all = b.pieces();
    const double* cached_mf = (use_mf && avg_mf) ? mf_deg_avg_table(n_occ) : nullptr;
    out.n = 0;
    out.ksq = b.square<KING>(c);
    for (Bitboard bb = occ_c; bb;) {
        Square s = pop_lsb(bb);
        PieceType pt = type_of(b.piece_on(s));
        Bitboard att = (pt == PAWN) ? attacks_bb(PAWN, s, c) : attacks_bb(pt, s, occ_all);
        int i = out.n++;
        out.sqs[i] = s;
        out.is_k[i] = (pt == KING);
        out.D[i] = att;
        out.A[i] = att & ~occ_c;
        out.init_m[i] = use_mf ? (cached_mf ? cached_mf[pt] : mf_deg_for_sq(b, c, s, q)) : 1.0;
    }
}

// mode 10: nk_log_ksafe (purest, no mf_deg)
// mode 11: rscf_mf_log_full (mf + log1p(mob) + turn + k_safe)
// mode 12: rscf_mf_sw (symmetric mf + mob, highest qhit%!)
// mode 13: rscf_mf_log_sym (symmetric mf + log1p(mob) + k_safe)
// mode 14: rscf_mf_log_see_ks (mf + log1p(mob) + exact hard SEE on emergent m + k_safe)
// mode 16: rscf_avgmf_log_sym (board-averaged mf_deg, symmetric, log1p(mob) + k_safe)
// mode 17: rscf_avgmf_log_nosw (board-averaged mf_deg, NO sw penalty, pure positional for qsearch!)
// mode 18: rscf_avgmf_log_see (board-averaged mf_deg + log1p(mob) + hard SEE + k_safe)
// mode 19: rscf_avgmf_log_full (board-averaged mf_deg + log1p(mob) + turn + k_safe)
// mode 20: h17 with ITERS=1, mode 21: h17 with ITERS=4, mode 22: h17 no k_safe, mode 23: c_0 only (ablation)
// mode 24: pure fast float h16 WITHOUT k_safe: sum sw * (c_0 + log1p(mob)), 3 loops
// mode 25: pure fast float h22 (no sw, no k_safe): sum (c_0 + log1p(mob)), 3 loops
// mode 26: pure fast float h24 with 4 loops (B2 check vs mode 24!)
inline double evaluate(const Position& b, int mode) {
    if (mode < 10) return Vacancy::score(b, mode);
    if (mode >= 24 && mode <= 26) {
        const int n_occ = popcount(b.pieces());
        const double* cached_mf = mf_deg_avg_table(n_occ);
        const Bitboard occ_all = b.pieces();
        const Color me = b.side_to_move(), op = ~me;
        int cnt[2] = {0, 0};
        uint8_t sqs[2][16];
        bool is_k[2][16];
        Bitboard D[2][16], A[2][16];
        float c0[2][16], m[2][16];
        for (int side = 0; side < 2; ++side) {
            Color c = side ? op : me;
            Bitboard occ_c = b.pieces(c);
            for (Bitboard bb = occ_c; bb;) {
                Square s = pop_lsb(bb);
                PieceType pt = type_of(b.piece_on(s));
                Bitboard att = (pt == PAWN) ? attacks_bb(PAWN, s, c) : attacks_bb(pt, s, occ_all);
                int i = cnt[side]++;
                sqs[side][i] = uint8_t(s);
                is_k[side][i] = (pt == KING);
                D[side][i] = att;
                A[side][i] = att & ~occ_c;
                float iv = float(cached_mf[pt]);
                c0[side][i] = iv;
                m[side][i] = iv;
            }
        }
        float g[2][64], p[2][64];
        const int iters = (mode == 26) ? 4 : 3;
        const bool need_sw = (mode != 25);
        for (int it = 0; it <= iters; ++it) {
            Bitboard touched = 0;
            for (int side = 0; side < 2; ++side) {
                for (int i = 0; i < cnt[side]; ++i) touched |= D[side][i];
            }
            std::memset(g, 0, sizeof g);
            for (int side = 0; side < 2; ++side) {
                for (int i = 0; i < cnt[side]; ++i) {
                    float meff = is_k[side][i] ? 64.0f : (m[side][i] > 0.5f ? m[side][i] : 0.5f);
                    float cond = 1.0f / meff;
                    for (Bitboard bb = D[side][i]; bb;) g[side][pop_lsb(bb)] += cond;
                }
            }
            if (it == iters) break;
            for (Bitboard tb = touched; tb;) {
                int sq = int(pop_lsb(tb));
                float g0 = g[0][sq], g1 = g[1][sq], den = g0 + g1;
                float p0 = (den > 0.0f) ? (g0 / den) : 0.5f;
                p[0][sq] = p0;
                p[1][sq] = 1.0f - p0;
            }
            for (int side = 0; side < 2; ++side) {
                for (int i = 0; i < cnt[side]; ++i) {
                    if (is_k[side][i]) continue;
                    float mob = 0.0f;
                    for (Bitboard bb = A[side][i]; bb;) mob += p[side][pop_lsb(bb)];
                    // Fast log1p(mob): still exact enough using std::logf
                    m[side][i] = c0[side][i] + std::logf(1.0f + mob);
                }
            }
            if (!need_sw && it == iters - 1) break;
        }
        float total = 0.0f;
        for (int side = 0; side < 2; ++side) {
            float sign = side ? -1.0f : 1.0f;
            int opp = 1 - side;
            for (int i = 0; i < cnt[side]; ++i) {
                if (is_k[side][i]) continue;
                float val = m[side][i];
                if (need_sw) {
                    int sq = sqs[side][i];
                    float gd = g[side][sq], ga = g[opp][sq];
                    float sw = 1.0f;
                    if (gd > 0.0f) {
                        if (ga > 0.0f) {
                            float ratt = 1.0f / ga;
                            sw = std::min(1.0f, ratt / (val > 1e-9f ? val : 1e-9f));
                        }
                    } else if (ga > 0.0f) {
                        sw = 0.0f;
                    }
                    val *= sw;
                }
                total += sign * val;
            }
        }
        return double(total);
    }
    bool use_mf = (mode != 10);
    bool avg_mf = (mode >= 16);
    int n_occ = popcount(b.pieces());
    double q[7];
    if (use_mf && !avg_mf) {
        for (int k = 0; k < 7; ++k) q[k] = binom(64 - n_occ, k) / binom(63, k);
    } else {
        for (int k = 0; k < 7; ++k) q[k] = 1.0;
    }

    Color me = b.side_to_move(), op = ~me;
    SideData sd[2];
    fill_side(b, me, q, use_mf, avg_mf, n_occ, sd[0]);
    fill_side(b, op, q, use_mf, avg_mf, n_occ, sd[1]);

    if (mode == 23) {
        double s = 0.0;
        for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) s += sd[0].init_m[i];
        for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) s -= sd[1].init_m[i];
        return s;
    }

    double m[2][16];
    for (int side = 0; side < 2; ++side)
        for (int i = 0; i < sd[side].n; ++i)
            m[side][i] = sd[side].init_m[i];

    double g[2][64], p[2][64], sw[2][16];
    const int ITERS = (mode == 20) ? 1 : (mode == 21) ? 4 : 3;
    for (int it = 0; it <= ITERS; ++it) {
        for (int side = 0; side < 2; ++side) {
            for (int sq = 0; sq < 64; ++sq) g[side][sq] = 0.0;
            for (int i = 0; i < sd[side].n; ++i) {
                double meff = sd[side].is_k[i] ? 64.0 : std::max(m[side][i], 0.5);
                double cond = 1.0 / meff;
                for (Bitboard bb = sd[side].D[i]; bb;) g[side][pop_lsb(bb)] += cond;
            }
        }
        for (int sq = 0; sq < 64; ++sq) {
            double den = g[0][sq] + g[1][sq];
            if (den > 0.0) { p[0][sq] = g[0][sq] / den; p[1][sq] = g[1][sq] / den; }
            else { p[0][sq] = 0.5; p[1][sq] = 0.5; }
        }
        if (it == ITERS) break;
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < sd[side].n; ++i) {
                if (sd[side].is_k[i]) { m[side][i] = 64.0; continue; }
                double mob = 0.0;
                for (Bitboard bb = sd[side].A[i]; bb;) mob += p[side][pop_lsb(bb)];
                if (mode == 10)      m[side][i] = 1.0 + mob;
                else if (mode == 12) m[side][i] = sd[side].init_m[i] + mob;
                else                 m[side][i] = sd[side].init_m[i] + std::log1p(mob);
            }
        }
    }

    for (int side = 0; side < 2; ++side) {
        int opp = 1 - side;
        for (int i = 0; i < sd[side].n; ++i) {
            if (sd[side].is_k[i]) { sw[side][i] = 1.0; continue; }
            int sq = int(sd[side].sqs[i]);
            double gd = g[side][sq], ga = g[opp][sq];
            if (gd > 0.0) {
                double ratt = (ga > 0.0) ? (1.0 / ga) : 1e9;
                sw[side][i] = std::min(1.0, ratt / std::max(m[side][i], 1e-9));
            } else {
                sw[side][i] = (ga > 0.0) ? 0.0 : 1.0;
            }
        }
    }

    auto kzone_mean = [&](int side) {
        Bitboard kz = square_bb(sd[side].ksq) | attacks_bb(KING, sd[side].ksq, Bitboard(0));
        double sum = 0.0; int cnt = 0;
        for (Bitboard bb = kz; bb;) { sum += p[side][pop_lsb(bb)]; ++cnt; }
        return cnt ? sum / cnt : 0.5;
    };
    double k_safe = kzone_mean(0) - kzone_mean(1);

    if (mode == 10) {
        double s = 0.0;
        for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) s += sw[0][i] * std::log1p(m[0][i]);
        for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) s -= sw[1][i] * std::log1p(m[1][i]);
        return s + k_safe;
    }
    if (mode == 17 || mode == 20 || mode == 21 || mode == 22) {
        double s = 0.0;
        for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) s += m[0][i];
        for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) s -= m[1][i];
        return (mode == 22) ? s : (s + k_safe);
    }
    if (mode == 12 || mode == 13 || mode == 16) {
        double s = 0.0;
        for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) s += sw[0][i] * m[0][i];
        for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) s -= sw[1][i] * m[1][i];
        return (mode == 12) ? s : (s + k_safe);
    }
    if (mode == 11 || mode == 19) {
        double base = 0.0, lb_max = 0.0, lw1 = 0.0, lw2 = 0.0;
        for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) {
            base += m[0][i];
            double lw = (1.0 - sw[0][i]) * m[0][i];
            if (lw >= lw1) { lw2 = lw1; lw1 = lw; }
            else if (lw > lw2) lw2 = lw;
        }
        for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) {
            base -= m[1][i];
            double lb = (1.0 - sw[1][i]) * m[1][i];
            if (lb > lb_max) lb_max = lb;
        }
        return base + lb_max - lw2 + k_safe;
    }
    // mode 14: exact hard SEE using emergent m[side][i]
    double base = 0.0;
    for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) base += m[0][i];
    for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) base -= m[1][i];
    double att_v[2][64][16]; int att_n[2][64]{};
    for (int side = 0; side < 2; ++side) {
        for (int i = 0; i < sd[side].n; ++i) if (!sd[side].is_k[i]) {
            double v = m[side][i];
            for (Bitboard bb = sd[side].D[i]; bb;) {
                int sq = int(pop_lsb(bb));
                att_v[side][sq][att_n[side][sq]++] = v;
            }
        }
    }
    for (int side = 0; side < 2; ++side)
        for (int sq = 0; sq < 64; ++sq)
            if (att_n[side][sq] > 1)
                std::sort(att_v[side][sq], att_v[side][sq] + att_n[side][sq]);
    auto hsee = [&](int sq, int target_side, double tval) {
        int atk_s = 1 - target_side, dfn_s = target_side;
        int na = att_n[atk_s][sq], nd = att_n[dfn_s][sq];
        if (!na) return 0.0;
        double seq[33]; int sl = 0; seq[sl++] = tval;
        int i = 0, j = 0;
        while (i < na) {
            seq[sl++] = att_v[atk_s][sq][i++];
            if (j < nd) seq[sl++] = att_v[dfn_s][sq][j++];
            else break;
        }
        double gg = 0.0;
        for (int d = sl - 2; d >= 0; --d) gg = std::max(0.0, seq[d] - gg);
        return gg;
    };
    double mt_max = 0.0, ot1 = 0.0, ot2 = 0.0;
    for (int i = 0; i < sd[1].n; ++i) if (!sd[1].is_k[i]) {
        int sq = int(sd[1].sqs[i]);
        double gain = hsee(sq, 1, m[1][i]);
        if (att_n[1][sq] == 0 && (attacks_bb(KING, sd[0].ksq, Bitboard(0)) & square_bb(Square(sq))))
            gain = m[1][i];
        if (gain > mt_max) mt_max = gain;
    }
    for (int i = 0; i < sd[0].n; ++i) if (!sd[0].is_k[i]) {
        int sq = int(sd[0].sqs[i]);
        double gain = hsee(sq, 0, m[0][i]);
        if (att_n[0][sq] == 0 && (attacks_bb(KING, sd[1].ksq, Bitboard(0)) & square_bb(Square(sq))))
            gain = m[0][i];
        if (gain >= ot1) { ot2 = ot1; ot1 = gain; }
        else if (gain > ot2) ot2 = gain;
    }
    return base + mt_max - ot2 + k_safe;
}

} // namespace Helium

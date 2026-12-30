// SPDX-License-Identifier: GPL-3.0-or-later
// Helium 2 v3: Ablate and push our new zero-parameter champion rscf_cf4!
// Modes:
//   201: rscf_cf1 (n=1 => pure RSCF with smooth 1/(1 + m*g) survival, zero recapture recursion)
//   202: rscf_cf2 (n=2)
//   203: rscf_cf3 (n=3)
//   204: rscf_cf4 (n=4, champion: 68.5/100 vs h16-search!)
//   205: rscf_cf6 (n=6)
//   206: rscf_cf8 (n=8)
//   210: rscf_cf4_noks (without k_safe)
//   211: rscf_cf4_nomf (c_0 = 1.0, zero mean-field degree!)
//   212: rscf_cf4_inloop (cf_dimless INSIDE the RSCF loop for p_c(s), mobility, and k_safe!)
//   213: rscf_cf4_inloop_nosw (cf_dimless inside loop, no readout sw)
//   214: rscf_cf4_half_turn (turn-aware: discount opp hanging attacks on mover? test 0.5 vs 1.0!)
//   215: rscf_cf4_square_admit (also add safe square-control bonus mean(p_c)?)
//   216: rscf_cf4_avg_cf_h16 (smooth blend of hard min and cf4? No, test cf4 with King-zone 2-hop!)
#include "helium_eval.h"
#include "evaluate.h"
#include "nnue/network.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace Helium3 {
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

// Also compute cf_dimless with a slight "quiet-position" factor on opp?
// Here: pure dimensionless variant with optional soft-cap `admit <= 1/mj`, already guaranteed since denom >= 1.
inline double evaluate(const Position& b, int mode) {
    int cf_n = 4;
    if (mode == 201) cf_n = 1;
    else if (mode == 202) cf_n = 2;
    else if (mode == 203) cf_n = 3;
    else if (mode == 204) cf_n = 4;
    else if (mode == 205) cf_n = 6;
    else if (mode == 206) cf_n = 8;

    const bool use_ks = (mode != 210);
    const bool use_mf = (mode != 211);
    const bool cf_in_loop = (mode == 212 || mode == 213);
    const bool use_sw = (mode != 213);
    const bool use_turn = (mode == 214);
    const bool use_sqctrl = (mode == 215);
    const bool use_kz2 = (mode == 216);

    const Bitboard occ = b.pieces();
    const int n_occ = popcount(occ);
    const double* tab = Helium::mf_deg_avg_table(n_occ);
    const Color me = b.side_to_move(), op = ~me;

    int cnt[2] = {0, 0};
    Square sqs[2][16];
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
            is_k[side][i] = (pt == KING);
            D[side][i] = att;
            A[side][i] = att & ~occ_c;
            double iv = use_mf ? tab[pt] : (pt == KING ? 64.0 : 1.0);
            c0[side][i] = iv;
            m[side][i] = iv;
        }
    }

    double g[2][64], p[2][64], pm[64]{};
    const int iters = cf_in_loop ? 2 : 3;
    for (int it = 0; it <= iters; ++it) {
        Bitboard touched = 0;
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < cnt[side]; ++i) {
                pm[sqs[side][i]] = is_k[side][i] ? 64.0 : std::max(m[side][i], 0.5);
                touched |= D[side][i];
            }
        std::memset(g, 0, sizeof g);
        if (cf_in_loop) {
            for (Bitboard tb = touched; tb;) {
                Square sq = pop_lsb(tb);
                Bitboard a0 = b.attackers_to(sq, occ) & occ & b.pieces(me);
                Bitboard a1 = b.attackers_to(sq, occ) & occ & b.pieces(op);
                if (a0) g[0][sq] = cf_dimless(b, sq, occ, me, a0, pm, 4);
                if (a1) g[1][sq] = cf_dimless(b, sq, occ, op, a1, pm, 4);
            }
        } else {
            for (int side = 0; side < 2; ++side) {
                for (int i = 0; i < cnt[side]; ++i) {
                    double cond = 1.0 / pm[sqs[side][i]];
                    for (Bitboard bb = D[side][i]; bb;) g[side][pop_lsb(bb)] += cond;
                }
            }
        }
        for (int sq = 0; sq < 64; ++sq) { p[0][sq] = 0.5; p[1][sq] = 0.5; }
        for (Bitboard tb = touched; tb;) {
            int sq = int(pop_lsb(tb));
            double g0 = g[0][sq], g1 = g[1][sq], den = g0 + g1;
            double p0 = (den > 0.0) ? (g0 / den) : 0.5;
            p[0][sq] = p0;
            p[1][sq] = 1.0 - p0;
        }
        if (it == iters) break;
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < cnt[side]; ++i) {
                if (is_k[side][i]) continue;
                double mob = 0.0;
                for (Bitboard bb = A[side][i]; bb;) mob += p[side][pop_lsb(bb)];
                m[side][i] = c0[side][i] + std::log1p(mob);
            }
        }
    }

    for (int side = 0; side < 2; ++side)
        for (int i = 0; i < cnt[side]; ++i)
            pm[sqs[side][i]] = is_k[side][i] ? 64.0 : std::max(m[side][i], 0.5);

    double total = 0.0;
    for (int side = 0; side < 2; ++side) {
        Color opp_c = side ? me : op;
        double sgn = side ? -1.0 : 1.0;
        for (int i = 0; i < cnt[side]; ++i) {
            if (is_k[side][i]) continue;
            double val = m[side][i];
            if (use_sw) {
                Square sq = sqs[side][i];
                Bitboard opp_atts = b.attackers_to(sq, occ) & occ & b.pieces(opp_c);
                double sw = 1.0;
                if (opp_atts) {
                    double br = cf_dimless(b, sq, occ, opp_c, opp_atts, pm, cf_n);
                    sw = 1.0 / (1.0 + val * br);
                    // Turn-aware check: mover can escape/respond first, opponent's hanging piece is vulnerable
                    if (use_turn && side == 0) sw = 0.5 + 0.5 * sw;
                }
                val *= sw;
            }
            total += sgn * val;
        }
    }

    double bonus = 0.0;
    if (use_ks) bonus += king_adj_avg(ksq[0], p[0]) - king_adj_avg(ksq[1], p[1]);
    if (use_sqctrl) {
        double sc = 0.0;
        for (int sq = 0; sq < 64; ++sq) sc += p[0][sq] - p[1][sq];
        bonus += sc / 64.0;
    }
    if (use_kz2) {
        // 2-hop attack pressure on enemy king zone weighted by control of attacking square
        double kz2[2] = {0.0, 0.0};
        for (int side = 0; side < 2; ++side) {
            int opp = 1 - side;
            int r0 = int(rank_of(ksq[opp])), f0 = int(file_of(ksq[opp]));
            Bitboard zone = 0;
            for (int dr = -1; dr <= 1; ++dr)
                for (int df = -1; df <= 1; ++df) {
                    if (!dr && !df) continue;
                    int r = r0 + dr, f = f0 + df;
                    if (r >= 0 && r < 8 && f >= 0 && f < 8) zone |= square_bb(Square(r * 8 + f));
                }
            double s = 0.0;
            for (int i = 0; i < cnt[side]; ++i) {
                Bitboard hit = D[side][i] & zone;
                if (hit) s += p[side][sqs[side][i]] * double(popcount(hit)) / std::max(1, popcount(D[side][i]));
            }
            kz2[side] = s;
        }
        bonus += kz2[0] - kz2[1];
    }
    return (total + bonus) / 2.4;
}

} // namespace Helium3

namespace Stockfish::Eval {
namespace NNUE {
void Network::load(const std::filesystem::path&, std::filesystem::path, EvalFile&) {}
void Network::verify(const std::function<void(std::string_view)>&, const EvalFile&, std::filesystem::path) const {}
void Network::export_embedded(const std::optional<std::filesystem::path>&) {}
usize Network::get_content_hash() const { return 0x48454C49554D33ULL; }
}
static int mode() {
    static const int selected = std::getenv("HELIUM3_MODE") ? std::atoi(std::getenv("HELIUM3_MODE")) : 204;
    return selected;
}
Value evaluate(const NNUE::Network&, const Position& p, NNUE::AccumulatorStack&, NNUE::AccumulatorCaches&) {
    int v = int(std::round(PawnValue * Helium3::evaluate(p, mode())));
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}
std::string trace(Position& p, const NNUE::Network&) {
    std::ostringstream s;
    s << "Helium3 mode " << mode() << " (no NNUE), pawns " << Helium3::evaluate(p, mode());
    return s.str();
}
}

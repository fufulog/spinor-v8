// SPDX-License-Identifier: GPL-3.0-or-later
// Helium 2 v4: combine the winning zero-parameter RSCF-CF ablations:
//   - cf3 (beat cf4 57.5/100 [50.5, 64.5])
//   - turn-aware rest-frame survival: mover avg of (escape=1, hit=sw) = 0.5 + 0.5*sw (beat cf4 60.0/100 [51.5, 68.0])
//   - cf_inloop (beat cf4 56.0/100 [48.0, 64.0])
// Modes:
//   301: cf2, 302: cf2_turn, 303: cf3_turn, 304: cf3_inloop_turn,
//   305: cf4_inloop_turn, 306: cf6_turn, 307: cf3_exact_turn (side==0 uses 1.0, side==1 uses sw? test vs 0.5!)
//   308: cf3_turn_fast (uses float? no, keep double exact first; speed check!)
#include "helium_eval.h"
#include "evaluate.h"
#include "nnue/network.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace Helium4 {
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

inline double evaluate(const Position& b, int mode) {
    int cf_n = 3;
    bool use_turn = true;
    bool in_loop = false;
    bool full_turn = false;
    if (mode == 301) { cf_n = 2; use_turn = false; }
    else if (mode == 302) { cf_n = 2; }
    else if (mode == 303) { cf_n = 3; }
    else if (mode == 304) { cf_n = 3; in_loop = true; }
    else if (mode == 305) { cf_n = 4; in_loop = true; }
    else if (mode == 306) { cf_n = 6; }
    else if (mode == 307) { cf_n = 3; full_turn = true; }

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
            c0[side][i] = tab[pt];
            m[side][i] = tab[pt];
        }
    }

    double g[2][64], p[2][64], pm[64]{};
    const int iters = in_loop ? 2 : 3;
    for (int it = 0; it <= iters; ++it) {
        Bitboard touched = 0;
        for (int side = 0; side < 2; ++side)
            for (int i = 0; i < cnt[side]; ++i) {
                pm[sqs[side][i]] = is_k[side][i] ? 64.0 : std::max(m[side][i], 0.5);
                touched |= D[side][i];
            }
        std::memset(g, 0, sizeof g);
        if (in_loop) {
            for (Bitboard tb = touched; tb;) {
                Square sq = pop_lsb(tb);
                Bitboard a0 = b.attackers_to(sq, occ) & occ & b.pieces(me);
                Bitboard a1 = b.attackers_to(sq, occ) & occ & b.pieces(op);
                if (a0) g[0][sq] = cf_dimless(b, sq, occ, me, a0, pm, cf_n);
                if (a1) g[1][sq] = cf_dimless(b, sq, occ, op, a1, pm, cf_n);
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
            Square sq = sqs[side][i];
            Bitboard opp_atts = b.attackers_to(sq, occ) & occ & b.pieces(opp_c);
            double sw = 1.0;
            if (opp_atts) {
                if (full_turn && side == 0) {
                    sw = 1.0;
                } else {
                    double br = cf_dimless(b, sq, occ, opp_c, opp_atts, pm, cf_n);
                    sw = 1.0 / (1.0 + val * br);
                    if (use_turn && side == 0) sw = 0.5 + 0.5 * sw;
                }
            }
            total += sgn * val * sw;
        }
    }
    double ksafe = king_adj_avg(ksq[0], p[0]) - king_adj_avg(ksq[1], p[1]);
    return (total + ksafe) / 2.4;
}

} // namespace Helium4

namespace Stockfish::Eval {
namespace NNUE {
void Network::load(const std::filesystem::path&, std::filesystem::path, EvalFile&) {}
void Network::verify(const std::function<void(std::string_view)>&, const EvalFile&, std::filesystem::path) const {}
void Network::export_embedded(const std::optional<std::filesystem::path>&) {}
usize Network::get_content_hash() const { return 0x48454C49554D34ULL; }
}
static int mode() {
    static const int selected = std::getenv("HELIUM4_MODE") ? std::atoi(std::getenv("HELIUM4_MODE")) : 303;
    return selected;
}
Value evaluate(const NNUE::Network&, const Position& p, NNUE::AccumulatorStack&, NNUE::AccumulatorCaches&) {
    int v = int(std::round(PawnValue * Helium4::evaluate(p, mode())));
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}
std::string trace(Position& p, const NNUE::Network&) {
    std::ostringstream s;
    s << "Helium4 mode " << mode() << " (no NNUE), pawns " << Helium4::evaluate(p, mode());
    return s.str();
}
}

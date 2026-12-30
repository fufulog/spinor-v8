// SPDX-License-Identifier: GPL-3.0-or-later
// Links Stockfish search with Helium zero-parameter RSCF evaluation (no NNUE).
#include "helium_eval.h"
#include "evaluate.h"
#include "nnue/network.h"
#include <cstdlib>
#include <sstream>
namespace Stockfish::Eval {
namespace NNUE {
void Network::load(const std::filesystem::path&, std::filesystem::path, EvalFile&) {}
void Network::verify(const std::function<void(std::string_view)>&, const EvalFile&, std::filesystem::path) const {}
void Network::export_embedded(const std::optional<std::filesystem::path>&) {}
usize Network::get_content_hash() const { return 0x48454C49554D31ULL; }
}
static int mode() {
    static const int selected = std::getenv("HELIUM_MODE") ? std::atoi(std::getenv("HELIUM_MODE")) : 11;
    return selected;
}
static double pawn_unit(int m) {
    if (m < 10) return 1.0;
    if (m == 10) return 1.13;
    if (m == 12) return 2.13;
    return 2.40;
}
Value evaluate(const NNUE::Network&, const Position& p, NNUE::AccumulatorStack&, NNUE::AccumulatorCaches&) {
    int m = mode();
    int v = int(std::round(PawnValue * Helium::evaluate(p, m) / pawn_unit(m)));
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}
std::string trace(Position& p, const NNUE::Network&) {
    int m = mode();
    std::ostringstream s;
    s << "Helium RSCF mode " << m << " (no NNUE), pawns " << Helium::evaluate(p, m) / pawn_unit(m);
    return s.str();
}
}

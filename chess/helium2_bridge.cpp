// SPDX-License-Identifier: GPL-3.0-or-later
#include "helium2_eval.h"
#include "evaluate.h"
#include "nnue/network.h"
#include <cstdlib>
#include <sstream>
namespace Stockfish::Eval {
namespace NNUE {
void Network::load(const std::filesystem::path&, std::filesystem::path, EvalFile&) {}
void Network::verify(const std::function<void(std::string_view)>&, const EvalFile&, std::filesystem::path) const {}
void Network::export_embedded(const std::optional<std::filesystem::path>&) {}
usize Network::get_content_hash() const { return 0x48454C49554D32ULL; }
}
static int mode() {
    static const int selected = std::getenv("HELIUM2_MODE") ? std::atoi(std::getenv("HELIUM2_MODE")) : 100;
    return selected;
}
Value evaluate(const NNUE::Network&, const Position& p, NNUE::AccumulatorStack&, NNUE::AccumulatorCaches&) {
    int v = int(std::round(PawnValue * Helium2::evaluate(p, mode())));
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}
std::string trace(Position& p, const NNUE::Network&) {
    std::ostringstream s;
    s << "Helium2 mode " << mode() << " (no NNUE), pawns " << Helium2::evaluate(p, mode());
    return s.str();
}
}

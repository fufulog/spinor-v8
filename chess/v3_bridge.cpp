// SPDX-License-Identifier: GPL-3.0-or-later
// This build links the local search code but no NNUE evaluator, file loader, or weights.
#include "v3_field.h"
#include "evaluate.h"
#include "nnue/network.h"
#include <cstdlib>
#include <sstream>
namespace Stockfish::Eval {
namespace NNUE {
void Network::load(const std::filesystem::path&,std::filesystem::path,EvalFile&) {}
void Network::verify(const std::function<void(std::string_view)>&,const EvalFile&,std::filesystem::path) const {}
void Network::export_embedded(const std::optional<std::filesystem::path>&) {}
usize Network::get_content_hash() const {return 0x415354524133ULL;}
}
static int mode(){
    static const int selected=std::getenv("ASTRA_FIELD")?std::atoi(std::getenv("ASTRA_FIELD")):2;
    return selected;
}
Value evaluate(const NNUE::Network&,const Position& p,NNUE::AccumulatorStack&,NNUE::AccumulatorCaches&){
    int v=int(std::round(PawnValue*Vacancy::score(p,mode())));
    return std::clamp(v,VALUE_TB_LOSS_IN_MAX_PLY+1,VALUE_TB_WIN_IN_MAX_PLY-1);
}
std::string trace(Position& p,const NNUE::Network&){
    std::ostringstream s;
    s<<"Vacancy evaluator "<<mode()<<" (no NNUE), pawns for side to move "<<Vacancy::score(p,mode());
    return s.str();
}
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Search adapter uses the public local engine code with its NNUE evaluation removed.
#include "astra4_power.h"
#include "evaluate.h"
#include "nnue/network.h"
#include <cstdlib>
#include <sstream>
namespace Stockfish::Eval {
namespace NNUE {
void Network::load(const std::filesystem::path&,std::filesystem::path,EvalFile&) {}
void Network::verify(const std::function<void(std::string_view)>&,const EvalFile&,std::filesystem::path) const {}
void Network::export_embedded(const std::optional<std::filesystem::path>&) {}
usize Network::get_content_hash() const {return 0x415354524134ULL;}
}
static int mode(){
    static const int selected=std::getenv("ASTRA4_MODE")?std::atoi(std::getenv("ASTRA4_MODE")):31;
    return selected;
}
Value evaluate(const NNUE::Network&,const Position& p,NNUE::AccumulatorStack&,NNUE::AccumulatorCaches&){
    int v=int(std::round(PawnValue*Power4::evaluate(p,mode())));
    return std::clamp(v,VALUE_TB_LOSS_IN_MAX_PLY+1,VALUE_TB_WIN_IN_MAX_PLY-1);
}
std::string trace(Position& p,const NNUE::Network&){
    std::ostringstream s;s<<"V4 local response "<<mode()<<" (no NNUE), pawns for side to move "<<Power4::evaluate(p,mode());return s.str();
}
}

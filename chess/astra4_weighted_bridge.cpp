// SPDX-License-Identifier: GPL-3.0-or-later
#define ASTRA4_EMBED
#include "astra4_data.cpp"
#include "astra4_admit.cpp"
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
struct Loaded {
    int roles,n;
    std::vector<double> mass;
    Loaded(){
        roles=std::atoi(std::getenv("ASTRA4_TABLES"));
        n=std::atoi(std::getenv("ASTRA4_REPLIES"));
        if(roles<1||roles>2||n<=0||n>32) std::abort();
        mass.resize(roles*4096);
        std::ifstream f(std::getenv("ASTRA4_WEIGHTS"),std::ios::binary);
        if(!f.read((char*)mass.data(),mass.size()*8))std::abort();
    }
};
double field(const Position&p){
    static const Loaded settings;
    thread_local Tree evaluator;
    auto r=encode(p,0,false);
    return evaluator.forward(r,settings.roles,settings.mass.data(),settings.n,nullptr)/(L2*1.75);
}
Value evaluate(const NNUE::Network&,const Position& p,NNUE::AccumulatorStack&,NNUE::AccumulatorCaches&){
    int v=int(std::round(PawnValue*field(p)));
    return std::clamp(v,VALUE_TB_LOSS_IN_MAX_PLY+1,VALUE_TB_WIN_IN_MAX_PLY-1);
}
std::string trace(Position& p,const NNUE::Network&){
    std::ostringstream s;s.precision(16);s<<"V4 learned response (no NNUE), pawns for side to move "<<field(p);return s.str();
}
}

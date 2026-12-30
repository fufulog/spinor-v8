// SPDX-License-Identifier: GPL-3.0-or-later
// Energy sharing in the equilibrium response. Node data come entirely from rules.
#pragma once
#include "astra4_response.h"
namespace Power4 {
using namespace Stockfish;using namespace Stockfish::Attacks;
struct Power {
    double w[64]{};
    int kind;
    Power(const Position&b,int mode):kind(mode){
        auto occ=b.pieces();auto degree=Vacancy::tab.cost[popcount(occ)];
        constexpr int dirs[7]={0,2,8,4,4,8,8};
        for(auto live=occ;live;){
            Square f=pop_lsb(live);
            auto pc=b.piece_on(f);auto t=type_of(pc);
            double m=t==KING?(4.*7/8+4.*49/64):degree[t];
            auto att=t==PAWN?attacks_bb(PAWN,f,color_of(pc)):attacks_bb(t,f,occ);
            int d=popcount(att);
            switch(mode){
                case 0:w[f]=1.;break;
                case 1:w[f]=1./m;break;                 // normalized in expectation
                case 2:w[f]=1./8;break;
                case 3:w[f]=1./64;break;
                case 4:w[f]=1./std::max(1,d);break;     // normalized per board
                case 5:w[f]=4./((1+d)*(1+d));break;     // amplitude 2/(1+d)
                case 6:w[f]=1.;break;                    // distance computed below
                case 7:w[f]=1./dirs[t];break;
                default:std::abort();
            }
        }
    }
    inline double operator()(Square f,Square s)const{
        if(kind!=6)return w[f];
        int d=std::max(std::abs(int(f)/8-int(s)/8),std::abs(int(f)%8-int(s)%8));
        return 1./(8*d);
    }
};
struct Contact {
    const Position&b;const Power& w;const double*gain;
    double flow(Square x,Square from,Color who,Bitboard occ,int n)const{
        double a=w(from,x);
        if(n<=1)return a;
        auto rest=occ^square_bb(from);
        auto opp=b.attackers_to(x,rest)&rest&b.pieces(~who);
        if(!opp)return a;
        auto type=type_of(b.piece_on(from));
        if(type==KING)return 0.;
        double total=0;
        while(opp)total+=flow(x,pop_lsb(opp),~who,rest,n-1);
        return a/(1.+gain[type]*total);
    }
};
struct Frame {
    double rest=0,initiative=0;
    double value(bool centre)const{return (centre?rest:initiative)/1.75;}
};
inline Frame response(const Position&b,int kind,int n=32){
    auto occ=b.pieces();auto us=b.side_to_move();
    auto m=Vacancy::tab.cost[popcount(occ)];auto gain=Vacancy::tab.gain[popcount(occ)];
    Power w(b,kind);
    Contact table{b,w,gain};
    double total=0,cap[2]{};
    for(int j=0;j<2;j++){
        auto side=j?~us:us;double c=1;
        for(auto src=b.pieces(side);src;){
            Square f=pop_lsb(src);auto t=type_of(b.piece_on(f));double u=1;
            auto actions=t==PAWN?attacks_bb(PAWN,f,side):attacks_bb(t,f,occ);
            for(auto branch=actions&~(b.pieces(side)|b.pieces(KING));branch;){
                Square x=pop_lsb(branch);
                double v=table.flow(x,f,side,occ,n);
                if(b.empty(x))u+=v;
                else c+=gain[type_of(b.piece_on(x))]*v;
            }
            total+=(j?-1.:1.)*(m[t]+std::log2(u));
        }
        cap[j]=std::log2(c);
    }
    return {total+.5*(cap[0]-cap[1]),total+cap[0]};
}
inline double evaluate(const Position&b,int mode){
    if(mode<50)return A4::evaluate(b,mode);
    return response(b,(mode-50)/2).value(mode%2);
}
}

// SPDX-License-Identifier: GPL-3.0-or-later
// Recompute every subset of the four global readouts on a common three-ply tree.
// Use only at early archive positions without relevant repetition or draw claims.
#include "v3_field.h"
#include <iostream>
#include <memory>
#include <iomanip>
#include <array>
using namespace Stockfish;
using Scores=std::array<double,16>;
std::string name(Square x){return std::string(1,char('a'+file_of(x)))+char('1'+rank_of(x));}
std::string uci(Move m){
    auto x=m.from_sq(),y=m.to_sq();
    if(m.type_of()==CASTLING)y=make_square(x<y?FILE_G:FILE_C,rank_of(x));
    return name(x)+name(y)+(m.type_of()==PROMOTION?std::string(1," pnbrqk"[m.promotion_type()]):"");
}
Scores solve(Position& b,int d){
    Scores q;
    MoveList<ALL> moves(b);
    if(!moves.size()){q.fill(b.checkers()?-1e9:0.);return q;}
    if(!d){
        auto x=Vacancy::terms(b,2);
        q.fill(x.capacity+x.contact);
        for(int i=0;i<16;i++)q[i]+=((i&1)?x.space:0.)+((i&2)?x.coord:0.)+((i&4)?x.royal:0.)+((i&8)?x.pawns:0.);
        return q;
    }
    q.fill(-1e9);
    for(auto m:moves){
        b.do_move(m);
        auto sub=solve(b,d-1);
        b.undo_move(m);
        for(int i=0;i<16;i++)q[i]=std::max(q[i],-sub[i]);
    }
    return q;
}
int main(){
    auto p=std::make_unique<Position>();
    std::string fen;std::cout<<std::setprecision(14);
    while(std::getline(std::cin,fen)){
        if(auto err=p->set(fen,false))throw std::runtime_error(err->what());
        for(auto m:MoveList<ALL>(*p)){
            p->do_move(m);auto sub=solve(*p,2);p->undo_move(m);
            std::cout<<uci(m);
            for(auto v:sub)std::cout<<' '<<-v;
            std::cout<<'\n';
        }
        std::cout<<"done"<<std::endl;
    }
}

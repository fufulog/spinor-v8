// SPDX-License-Identifier: GPL-3.0-or-later
// One line per query: mode depth initial-FEN [;UCI moves]. Return static terms and root scores.
// Search every root move with an open window, no check extensions or quiescence.
#include "v3_field.h"
#include <memory>
#include <iostream>
#include <sstream>
#include <iomanip>
using namespace Stockfish;
constexpr double INF=1.e9;
std::string uci(Move m){
    auto name=[](Square x){return std::string(1,char('a'+file_of(x)))+char('1'+rank_of(x));};
    auto x=m.from_sq(),y=m.to_sq();
    if(m.type_of()==CASTLING)y=make_square(x<y?FILE_G:FILE_C,rank_of(x));
    return name(x)+name(y)+(m.type_of()==PROMOTION?std::string(1," pnbrqk"[m.promotion_type()]):"");
}
bool insufficient(const Position& b){
    if(b.pieces(PAWN,QUEEN,ROOK))return false;
    if(b.pieces(KNIGHT))return popcount(b.pieces())<=3;
    auto bishops=b.pieces(BISHOP);
    return !(bishops&0x55aa55aa55aa55aaULL)||!(bishops&0xaa55aa55aa55aa55ULL);
}
double ab(Position& b,int mode,int d,double alpha,double beta){
    MoveList<ALL> legal(b);
    if(!legal.size())return b.checkers()?-INF:0.;
    if(b.is_draw(0)||insufficient(b))return 0.;
    if(!d)return Vacancy::score(b,mode);
    double best=-INF;
    for(Move m:legal){
        b.do_move(m);
        auto val=-ab(b,mode,d-1,-beta,-alpha);
        b.undo_move(m);
        best=std::max(best,val); alpha=std::max(alpha,best);
        if(alpha>=beta)break;
    }
    return best;
}
int main(){
    auto ptr=std::make_unique<Position>();auto& b=*ptr;
    std::string line;
    std::cout<<std::setprecision(15);
    while(std::getline(std::cin,line)){
        std::istringstream q(line);int mode,depth;q>>mode>>depth;
        std::string fen,word;std::getline(q>>std::ws,fen,';');
        if(auto err=b.set(fen,false))throw std::runtime_error(err->what());
        while(q>>word){
            bool found=false;
            for(auto m:MoveList<ALL>(b))if(uci(m)==word){b.do_move(m);found=true;break;}
            if(!found)throw std::runtime_error("Illegal history "+word);
        }
        auto t=Vacancy::terms(b,mode);
        std::cout<<t.total()/1.75<<" "<<t.capacity<<" "<<t.contact<<" "<<t.space<<" "<<t.coord<<" "<<t.royal<<" "<<t.pawns;
        if(depth>0)for(Move m:MoveList<ALL>(b)){
            b.do_move(m);
            auto v=-ab(b,mode,depth-1,-INF,INF);
            b.undo_move(m);
            std::cout<<" "<<uci(m)<<" "<<v;
        }
        std::cout<<std::endl;
    }
}

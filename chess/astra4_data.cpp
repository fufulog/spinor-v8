// SPDX-License-Identifier: GPL-3.0-or-later
// Generate train/move cache, reusing only the move and attack code from local Stockfish.
#include "astra4_record.h"
#include "position.h"
#include "movegen.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <memory>
#include <string>
#include <algorithm>
using namespace Stockfish;
using namespace Stockfish::Attacks;
std::string name(Move m) {
    auto sq=[](Square x){return std::string(1,char('a'+file_of(x)))+char('1'+rank_of(x));};
    auto a=m.from_sq(),b=m.to_sq();
    if(m.type_of()==CASTLING)b=make_square(a<b?FILE_G:FILE_C,rank_of(a));
    return sq(a)+sq(b)+(m.type_of()==PROMOTION?std::string(1," pnbrqk"[m.promotion_type()]):"");
}
bool insufficient(const Position& b) {
    if(b.pieces(PAWN,QUEEN,ROOK))return false;
    if(b.pieces(KNIGHT))return popcount(b.pieces())<=3;
    auto z=b.pieces(BISHOP);
    return !(z & 0x55aa55aa55aa55aaULL)||!(z & 0xaa55aa55aa55aa55ULL);
}
Record encode(const Position& b, int cp, bool child) {
    Record a{};
    const Color us=b.side_to_move();
    int flip=us==BLACK?56:0;
    auto occ=b.pieces();
    auto src=flip?__builtin_bswap64(occ):occ;
    for(;src;){
        int i=a.n++,s=pop_lsb(src);
        auto orig=Square(s^flip); auto piece=b.piece_on(orig);
        Color side=color_of(piece); auto type=type_of(piece);
        a.src[i]=s; a.token[s]=int(type)+6*(side!=us);
        auto att=type==PAWN?attacks_bb(PAWN,orig,side):attacks_bb(type,orig,occ);
        a.targets[i]=flip?__builtin_bswap64(att):att;
    }
    for(int j=0;j<4;j++)if(b.can_castle(CastlingRights(1<<(j^(flip?2:0)))))a.rights|=1<<j;
    a.ep=b.ep_square()==SQ_NONE?64:int(b.ep_square())^flip;
    a.clock=std::min(255,b.rule50_count());
    a.cp=cp; a.check=bool(b.checkers()); a.term=2;
    if(child){
        if(!MoveList<ALL>(b).size())a.term=b.checkers()?-1:0;
        else if(insufficient(b)||b.rule50_count()>=100)a.term=0;
    }
    return a;
}
#ifndef ASTRA4_EMBED
int main(int argc,char**argv) {
    // stdin: parent row number, whether to generate moves, and the original line.
    if(argc!=2)throw std::runtime_error("provide output directory");
    std::string path=argv[1];
    std::ofstream out(path+"/root.dat",std::ios::binary),ch(path+"/children.dat",std::ios::binary),m(path+"/moves.tsv");
    auto ptr=std::make_unique<Position>(); auto& b=*ptr;
    std::string fen,cp,truth; int id,build;
    int n=0,child=0;
    while(std::cin>>id>>build){
        std::getline(std::cin>>std::ws,fen,';');std::getline(std::cin,cp,';');std::getline(std::cin,truth);
        if(id!=n++)throw std::runtime_error("row number");
        if(auto e=b.set(fen,false))throw std::runtime_error(e->what());
        auto a=encode(b,std::stoi(cp),false);
        out.write((const char*)&a,sizeof(a));
        if(!build)continue;
        bool found=false;
        for(auto mv:MoveList<ALL>(b)){
            auto u=name(mv); bool best=u==truth;found|=best;
            bool quiet=!b.capture(mv)&&mv.type_of()!=PROMOTION&&!b.gives_check(mv);
            b.do_move(mv);
            auto c=encode(b,0,true);ch.write((const char*)&c,sizeof(c));
            m<<id<<'\t'<<u<<'\t'<<best<<'\t'<<quiet<<'\t'<<int(c.term)<<'\n'; child++;
            b.undo_move(mv);
        }
        if(!found)throw std::runtime_error("label not legal at "+fen);
    }
    if(!out||!m||!ch)throw std::runtime_error("could not write cache");
    std::cerr<<"parents "<<n<<" children "<<child<<std::endl;
}
#endif

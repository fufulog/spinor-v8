// SPDX-License-Identifier: GPL-3.0-or-later
#define ASTRA4_EMBED
#include "astra4_data.cpp"
#include "astra4_power.h"
void summarize(const Position&b,int index,int label){
    double row[28]{};
    row[0]=index;row[1]=label;
    for(int j=0;j<8;j++){
        auto z=Power4::response(b,j);
        row[2+2*j]=z.value(false);row[3+2*j]=z.value(true);
        if(j==0 && index<2000)for(int side=0;side<2;side++)
            if(std::abs(z.value(side)-A4::evaluate(b,31+side))>1.e-9)throw std::runtime_error("unit boundary disagreement");
    }
    row[18]=A4::evaluate(b,0);row[19]=A4::evaluate(b,1);
    row[20]=A4::evaluate(b,16);row[21]=A4::evaluate(b,17);
    for(int n=1;n<=6;n++)row[21+n]=Power4::response(b,1,n).value(false);
    if(std::fwrite(row,sizeof(double),28,stdout)!=28)throw std::runtime_error("short write");
}
int main(){
    auto ptr=std::make_unique<Position>();auto&b=*ptr;
    int id,moves;std::string fen,best;
    while(std::cin>>id>>moves){
        std::getline(std::cin>>std::ws,fen,';');std::getline(std::cin,best);
        if(auto e=b.set(fen,false))throw std::runtime_error(e->what());
        summarize(b,id,-1);
        if(!moves)continue;
        int found=0;
        for(auto m:MoveList<ALL>(b)){
            bool gold=name(m)==best;found+=gold;
            bool quiet=!b.capture(m)&&m.type_of()!=PROMOTION&&!b.gives_check(m);
            b.do_move(m);
            int draw=b.rule50_count()>=100||insufficient(b),mate=0;
            if(!MoveList<ALL>(b).size()){mate=!!b.checkers();draw=!mate;}
            summarize(b,id,gold+2*quiet+4*draw+8*mate);
            b.undo_move(m);
        }
        if(found!=1)throw std::runtime_error("best move not legal");
    }
}

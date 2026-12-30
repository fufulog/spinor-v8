// SPDX-License-Identifier: GPL-3.0-or-later
#define ASTRA4_EMBED
#include "astra4_data.cpp"
#include "astra4_response.h"
#include <chrono>
#include <iomanip>
void one(Position&b,bool verify){
    auto y=A4::response(b);
    if(verify)for(int k:{31,32,33})if(std::abs(y.evaluate(k)-A4::evaluate(b,k)*1.75)>1.e-9)throw std::runtime_error("fast mismatch");
    for(int k:{0,1,16,17})std::cout<<' '<<A4::evaluate(b,k);
    for(int k=30;k<=44;k++)std::cout<<' '<<y.evaluate(k)/1.75;
    for(int n:{1,2,3,4,5,6,8}){
        auto z=A4::response(b,n);
        std::cout<<' '<<z.evaluate(31)/1.75<<' '<<z.evaluate(32)/1.75;
    }
    std::cout<<' '<<A4::evaluate(b,48)<<'\n';
}
int main(){
    std::string fen;int id,child;int n=0;
    auto p=std::make_unique<Position>();auto&b=*p;
    std::cout<<std::setprecision(13);
    while(std::cin>>id>>child){
        std::getline(std::cin>>std::ws,fen);
        if(auto e=b.set(fen,false))throw std::runtime_error(e->what());
        std::cout<<id<<" -";one(b,n++<2000);
        if(child)for(auto m:MoveList<ALL>(b)){
            std::cout<<id<<' '<<name(m);
            b.do_move(m);one(b,n<=100);b.undo_move(m);
        }
    }
}

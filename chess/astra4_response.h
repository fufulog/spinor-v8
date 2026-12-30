// SPDX-License-Identifier: GPL-3.0-or-later
// Input admittance of local families of actions. All quantities below are in bits.
// Sequential replies share a site. Independent origin options compose by products.
// Optional board closure for chess. No neural features or learned weights.
#pragma once
#include "helium_eval.h"
#include <array>
#include <bit>
#include <cmath>
namespace A4 {
using namespace Stockfish;
using namespace Stockfish::Attacks;
struct Contact {
    const Position &b;
    const double *gain;
    bool release;
    int budget;
    inline Bitboard attacks(Square s,Bitboard occ)const{
        return (release?b.attackers_to(s,occ):b.attackers_to(s))&occ;
    }
    // At each visit an origin is removed. Newly unmasked rays are available.
    double branch(Square s,Bitboard occ,Color c,Bitboard live,int n)const{
        if(!n || !live)return 0.;
        if(n==1)return popcount(live);
        double acc=0.;
        for(;live;){
            auto from=pop_lsb(live);
            auto t=type_of(b.piece_on(from));
            Bitboard rest=occ^square_bb(from);
            auto opp=attacks(s,rest)&b.pieces(~c);
            if(!opp)acc+=1.;
            else if(t!=KING)acc+=1./(1.+gain[t]*branch(s,rest,~c,opp,n-1));
        }
        return acc;
    }
    inline double access(Square s,Square from,PieceType t,Color c,Bitboard occ)const{
        if(budget<=1)return 1.;
        Bitboard rest=occ^square_bb(from);
        Bitboard opp=attacks(s,rest)&b.pieces(~c);
        if(!opp)return 1.;
        if(t==KING)return 0.;
        return 1./(1.+gain[t]*branch(s,rest,~c,opp,budget-1));
    }
};
struct Obs {
    double reserve=0,origin=0,global=0,contact[2]{},combined=0,free=0,all=0,site=0,activity=0;
    double evaluate(int m)const{
        const double centre=.5*(contact[0]-contact[1]);
        switch(m){
        case 30:return reserve+global+contact[0];     // merged quiet choices
        case 31:return reserve+origin+contact[0];     // initiative
        case 32:return reserve+origin+centre;        // rest frame
        case 33:return reserve+origin;
        case 34:return reserve+contact[0];
        case 35:return reserve;
        case 36:return reserve+combined;             // all contact choices by origin
        case 37:return reserve+free;                 // no contested replies
        case 38:return reserve+site+contact[0];       // quiet choices by site
        case 39:return origin+contact[0];             // no reserve skip
        case 40:return reserve+activity+contact[0];   // no cost for entering occupied sites
        case 41:return reserve+all+contact[0];        // all destinations as latent opportunities
        case 42:return reserve+site+centre;
        case 43:return reserve+activity+centre;
        case 44:return reserve+all+centre;
        default:return 0.;
        }
    }
};
// Detailed version for static ablations. Terminal results are external.
inline Obs response(const Position&b,int n=32,bool release=true){
    auto us=b.side_to_move(); auto occ=b.pieces();int k=popcount(occ);
    auto cost=Vacancy::tab.cost[k];auto gain=Vacancy::tab.gain[k];
    Contact input{b,gain,release,n};
    Obs y;
    for(int side=0;side<2;side++){
        auto c=side?~us:us;double sign=side?-1.:1.;
        double quietSum=1,cp=1,bySite[64]{};
        for(Bitboard src=b.pieces(c);src;){
            auto from=pop_lsb(src); auto t=type_of(b.piece_on(from));
            auto rays=t==PAWN?attacks_bb(PAWN,from,c):attacks_bb(t,from,occ);
            y.reserve+=sign*cost[t];
            double q=1,armed=0,live=0;
            y.free+=sign*std::log2(1.+popcount(rays&~occ));
            y.all+=sign*std::log2(1.+popcount(rays&~b.pieces(c)));
            for(auto m=rays&~(b.pieces(c)|b.pieces(KING));m;){
                Square x=pop_lsb(m);double p=input.access(x,from,t,c,occ);
                if(b.empty(x)){q+=p;quietSum+=p;bySite[x]+=p;}
                else{double g=gain[type_of(b.piece_on(x))]*p;armed+=g;cp+=g;live+=p;}
            }
            y.origin+=sign*std::log2(q);
            y.activity+=sign*std::log2(q+live);
            y.combined+=sign*std::log2(q+armed);
        }
        y.contact[side]=std::log2(cp);
        y.global+=sign*std::log2(quietSum);
        for(double q:bySite)if(q)y.site+=sign*std::log2(1.+q);
    }
    return y;
}
// Search implementation. Skip unused observables and fast-path all unopposed destinations.
inline double principal(const Position& b,int mode=31,int budget=32,bool release=true){
    auto us=b.side_to_move(); auto occ=b.pieces();int k=popcount(occ);
    auto cost=Vacancy::tab.cost[k];auto gain=Vacancy::tab.gain[k];
    Contact input{b,gain,release,budget};double value=0.;
    for(int side=0;side<2;side++){
        auto c=side?~us:us;double total=0.,cp=1.;
        for(Bitboard src=b.pieces(c);src;){
            auto from=pop_lsb(src); auto t=type_of(b.piece_on(from));
            auto rays=t==PAWN?attacks_bb(PAWN,from,c):attacks_bb(t,from,occ);
            total+=cost[t];
            double q=1;
            for(auto m=rays&~(b.pieces(c)|b.pieces(KING));m;){
                Square x=pop_lsb(m);
                if(!b.empty(x)&&mode==31&&side)continue;
                if(!b.empty(x)&&mode==33)continue;
                double p=input.access(x,from,t,c,occ);
                if(b.empty(x))q+=p;
                else cp+=gain[type_of(b.piece_on(x))]*p;
            }
            total+=std::log2(q);
        }
        if(mode==31 || mode==32)total+=(mode==31?1.:.5)*std::log2(cp);
        value+=side?-total:total;
    }
    return value;
}
inline double evaluate(const Position& b,int mode){
    if(mode==0||mode==1)return Vacancy::score(b,mode);
    if(mode<30)return Helium::evaluate(b,mode)/2.4;
    if(mode>=31&&mode<=33)return principal(b,mode)/1.75;
    if(mode==45)return principal(b,31,3)/1.75;
    if(mode==46)return principal(b,31,4)/1.75;
    if(mode==47)return principal(b,31,1)/1.75;
    if(mode==48)return principal(b,31,32,false)/1.75;
    return response(b).evaluate(mode)/1.75;
}
}

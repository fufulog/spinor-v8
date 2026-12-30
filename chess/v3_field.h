// SPDX-License-Identifier: GPL-3.0-or-later
// Static board field. Position handling comes from the adjacent Stockfish sources.
// Mode 0 material, 1 v2, 2 v3, 3 v3 without propagation, 4 v3 without tactical term.
#pragma once
#include "position.h"
#include "movegen.h"
#include <algorithm>
#include <cmath>
#include <array>
#include <immintrin.h>

namespace Vacancy {
using namespace Stockfish;
using namespace Stockfish::Attacks;
struct Tables {
    double cost[33][7]{}, gain[33][7]{};
    double atten[64][64]{};
    Tables(){
        for(int n=2;n<=32;n++){
            auto d=cost[n];
            d[PAWN]=7./4; d[KNIGHT]=21./4;
            double p=1.;
            for(int r=1;r<=7;r++){
                double x=(8.-r)/8.;
                d[ROOK]+=4*x*p;
                d[BISHOP]+=4*x*x*p;
                p*=(65.-n-r)/(64.-r);
            }
            d[QUEEN]=d[ROOK]+d[BISHOP];
            for(int t=1;t<=6;t++)gain[n][t]=std::exp2(d[t]);
        }
        for(int i=0;i<64;i++)for(int j=0;j<64;j++)
            atten[i][j]=std::exp2(1-std::max(std::abs(i/8-j/8),std::abs(i%8-j%8)));
    }
};
inline const Tables tab;
// A frozen contest inside one square, used for the v2 control and local captures.
inline double current(const Position& b,Bitboard a,Bitboard z,const double* gain){
    if(!z)return popcount(a);
    if(!a)return 0;
    double sum=0;
    for(Bitboard u=a&~b.pieces(KING);u;){
        auto i=pop_lsb(u);
        sum+=1./(1.+gain[type_of(b.piece_on(i))]*current(b,z,a^square_bb(i),gain));
    }
    return sum;
}
struct Terms{
    double capacity=0,contact=0,space=0,coord=0,royal=0,pawns=0;
    double total()const{return capacity+contact+space+coord+royal+pawns;}
};
// Padded rank for eight neighboring loads in one vector operation.
// Transmit only through holes. The last sweep samples occupied sites as well.
inline void transport(const float* src,const float* inverse,const float* empty,float* out,int steps){
    alignas(32) float work[2][160]{};
    float* prev=work[0]+17;float* next=work[1]+17;
    for(int k=1;k<=steps;k++){
        for(int i=0;i<64;i+=8){
            auto p=prev+i*2;
            __m256 a=_mm256_add_ps(_mm256_loadu_ps(p-17),_mm256_loadu_ps(p-15));
            __m256 b=_mm256_add_ps(_mm256_loadu_ps(p+15),_mm256_loadu_ps(p+17));
            __m256 c=_mm256_add_ps(_mm256_loadu_ps(p-1),_mm256_loadu_ps(p+1));
            __m256 d=_mm256_add_ps(_mm256_loadu_ps(p-16),_mm256_loadu_ps(p+16));
            auto sum=_mm256_add_ps(_mm256_add_ps(a,b),_mm256_add_ps(c,d));
            auto x=_mm256_mul_ps(_mm256_fmadd_ps(sum,_mm256_set1_ps(.125f),_mm256_loadu_ps(src+i)),_mm256_loadu_ps(inverse+i));
            if(k==steps)_mm256_storeu_ps(out+i,x);
            else _mm256_storeu_ps(next+i*2,_mm256_mul_ps(x,_mm256_loadu_ps(empty+i)));
        }
        std::swap(prev,next);
    }
}
inline Terms terms(const Position& b,int mode){
    Terms v;
    const Color us=b.side_to_move();
    const Bitboard occ=b.pieces();
    const int n=popcount(occ);
    const double *d=tab.cost[n],*gain=tab.gain[n];
    if(mode==0) {
        constexpr int prices[7]={0,1,3,3,5,9,0};
        for(int t=1;t<=5;t++)
            v.capacity+=1.75*prices[t]*(popcount(b.pieces(us,PieceType(t)))-popcount(b.pieces(~us,PieceType(t))));
        return v;
    }
    for(int t=1;t<=5;t++)
        v.capacity+=d[t]*(popcount(b.pieces(us,PieceType(t)))-popcount(b.pieces(~us,PieceType(t))));
    if(mode!=4){
        double win=1;
        for(Bitboard t=b.pieces(~us)&~b.pieces(KING);t;){
            Square s=pop_lsb(t);
            auto m=b.attackers_to(s),a=m&b.pieces(us);
            if(a)win+=gain[type_of(b.piece_on(s))]*current(b,a,m&b.pieces(~us),gain);
        }
        v.contact=std::log2(win);
    }
    if(mode==1){
        double f=1,g=1;
        for(Bitboard e=~occ;e;){
            auto m=b.attackers_to(pop_lsb(e)),a=m&b.pieces(us),z=m&b.pieces(~us);
            f+=current(b,a,z,gain);g+=current(b,z,a,gain);
        }
        v.space=std::log2(f/g);
        return v;
    }
    alignas(32) float source[2][64]{},inverse[64],empty[64],u[2][64];
    Bitboard moves[64];
    double force[2]{};
    const double start=2*(d[KNIGHT]+d[BISHOP]+d[ROOK])+d[QUEEN];
    for(Color c:{WHITE,BLACK}){
        for(Bitboard group=b.pieces(c);group;){
            auto s=pop_lsb(group);auto t=type_of(b.piece_on(s));
            auto mask=t==PAWN?attacks_bb(t,s,c):attacks_bb(t,s,occ);
            moves[s]=mask;
            if(t!=PAWN && t!=KING)force[c]+=d[t];
            while(mask)source[c][pop_lsb(mask)]+=1.f;
        }
    }
    for(int x=0;x<64;x++){
        inverse[x]=1.f/(1.f+source[0][x]+source[1][x]);
        empty[x]=float(((occ>>x)&1)==0);
    }
    for(Color c:{WHITE,BLACK})
        transport(source[c],inverse,empty,u[c],mode==3?1:8);
    for(Color c:{us,~us}){
        double sign=c==us?1:-1;
        const float *friendly=u[c],*enemy=u[~c];
        double territory=0.,prod=1.,survival=1.,pawn=0.;
        for(int x=0;x<64;x++)territory+=friendly[x]*empty[x];
        // Independent piece options. A trapped officer contributes its idle action only.
        for(Bitboard group=b.pieces(c)&~b.pieces(PAWN,KING);group;){
            auto s=pop_lsb(group);
            const double cost=d[type_of(b.piece_on(s))];
            double destinations=1;
            for(Bitboard t=moves[s]&~b.pieces(c);t;){
                auto x=pop_lsb(t);
                destinations+=1./(1.+cost*enemy[x]);
            }
            prod*=destinations/(1.+cost);
        }
        // Back-project pressure along open checking lines, including their first blocker.
        Square king=b.square<KING>(c);
        for(Bitboard ray=attacks_bb(QUEEN,king,occ);ray;){
            auto x=pop_lsb(ray);
            survival*=1.-tab.atten[king][x]*enemy[x];
        }
        for(Bitboard group=b.pieces(c,PAWN);group;){
            auto s=pop_lsb(group);
            double passage=1.;
            for(int x=int(s)+(c==WHITE?8:-8);x>=0 && x<64;x+=(c==WHITE?8:-8)){
                if(!empty[x]){passage=0;break;}
                passage*=.5*(1.-enemy[x]);
            }
            pawn+=(d[QUEEN]-d[PAWN])*passage-enemy[s];
        }
        v.space+=sign*territory/8;
        v.coord+=sign*std::log2(prod)/3;
        v.royal+=sign*force[~c]/start*std::log2(survival);
        v.pawns+=sign*pawn;
    }
    return v;
}
inline double score(const Position& b,int mode){return terms(b,mode).total()/1.75;}
}

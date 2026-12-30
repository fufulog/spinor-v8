// SPDX-License-Identifier: GPL-3.0-or-later
// Resolvent phase of signed, normalized path projectors. No iteration in time.
// Work only on the upper triangle of I+iH. Real parts of all pivots are >=1.
#pragma once
#include "v3_field.h"
#include <numbers>
namespace Phase {
using namespace Stockfish;
using namespace Stockfish::Attacks;
struct Matrix{
    alignas(32) double r[64][64]{}, im[64][64]{};
    void path(Bitboard mask,int sign){
        double w=double(sign)/popcount(mask);
        while(mask){
            Square x=pop_lsb(mask);
            im[x][x]+=w;
            for(Bitboard rest=mask;rest;)im[x][pop_lsb(rest)]+=w;
        }
    }
    double trace_angle(){
        double sum=0;
        for(int i=0;i<64;i++){
            double a=1+r[i][i],b=im[i][i];
            sum+=std::atan2(b,a);
            double inv=1./(a*a+b*b);
            for(int j=i+1;j<64;j++){
                double c=r[i][j],d=im[i][j];
                if(c==0 && d==0)continue;
                double u=(a*c+b*d)*inv,v=(a*d-b*c)*inv;
                auto *ri=r[i], *si=im[i], *rj=r[j], *sj=im[j];
                #pragma GCC ivdep
                for(int k=j;k<64;k++){
                    rj[k]-=u*ri[k]-v*si[k];
                    sj[k]-=u*si[k]+v*ri[k];
                }
            }
        }
        return sum;
    }
};
// One elementary geometric channel per open attack to a non-friendly target.
// Its support includes the source, every required vacancy, and the destination.
inline double evaluate(const Position& b){
    Matrix h;
    for(Color side:{b.side_to_move(),~b.side_to_move()}){
        int sign=side==b.side_to_move()?1:-1;
        for(Bitboard group=b.pieces(side);group;){
            Square i=pop_lsb(group);
            PieceType pt=type_of(b.piece_on(i));
            auto reach=pt==PAWN?attacks_bb(pt,i,side):attacks_bb(pt,i,b.pieces());
            for(Bitboard a=reach&~b.pieces(side);a;){
                Square x=pop_lsb(a);
                h.path(square_bb(i)|between_bb(i,x)|square_bb(x),sign);
            }
        }
    }
    return (2./std::numbers::pi)*h.trace_angle()/64.;
}
// The ablation binary also supplies the legacy opponents. Mode 5 always uses Phase.
inline Vacancy::Terms terms(const Position& b,int mode){
    if(mode!=5)return Vacancy::terms(b,mode);
    Vacancy::Terms result;
    // Interface adapter only. v3_depth divides totals by 1.75. Undo its legacy
    // conversion and use the unaveraged phase (64 times the bounded result).
    result.space=1.75*64*evaluate(b);
    return result;
}
inline double score(const Position& b,int mode){
    return mode==5?64*evaluate(b):Vacancy::score(b,mode);
}
}

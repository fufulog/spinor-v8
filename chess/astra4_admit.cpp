// SPDX-License-Identifier: GPL-3.0-or-later
// Scalar quotient of scaled SL(2,R) edges. Forward and reverse sweep on dynamic
// recapture trees. The unit-weight, full-depth score equals A4::principal(mode=31).
#include "astra4_record.h"
#include <algorithm>
#include <vector>
#include <cmath>
#include <cassert>
#include <cstdint>
namespace {
using U=uint64_t;
constexpr double L2=0.69314718055994530942;
inline U bit(int x){return U(1)<<x;}
inline int next(U& x){int f=__builtin_ctzll(x);x&=x-1;return f;}
struct Tables{
    double c[33][7]{},gain[33][7]{};
    U behind[64][64]{};
    int line[64][64]{};
    Tables(){
        for(int n=2;n<=32;n++){
            c[n][1]=1.75;c[n][2]=5.25;
            double p=1.;
            for(int j=1;j<=7;j++){
                double u=1.-j/8.;
                c[n][4]+=4*u*p;c[n][3]+=4*u*u*p;
                p*=(65.-n-j)/(64.-j);
            }
            c[n][5]=c[n][3]+c[n][4];
            for(int t=0;t<7;t++)gain[n][t]=std::exp2(c[n][t]);
        }
        for(int s=0;s<64;s++)for(int i=0;i<64;i++){
            if(i==s)continue;
            int a=i%8-s%8,b=i/8-s/8;
            if(a&&b&&std::abs(a)!=std::abs(b))continue;
            a=(a>0)-(a<0);b=(b>0)-(b<0);
            line[s][i]=a&&b?3:4;
            for(int x=i%8+a,y=i/8+b;x>=0&&x<8&&y>=0&&y<8;x+=a,y+=b)
                behind[s][i]|=bit(8*y+x);
        }
    }
} tab;
struct Entry{int id,end;double x,den;};
struct Tree{
    U src[64],side[2],occ;
    int type[64],owner[64],slot[64];
    std::vector<Entry> trace;
    const double*gain;const double*weights;
    bool grad;
    double action(int s,int i,int player,U active,U occupied,int depth){
        int index=slot[i]+(s^(player?56:0));
        int pos=int(trace.size());
        if(grad)trace.emplace_back();
        double den=1;
        if(depth>1){
            U rest=occupied^bit(i);U live=active^bit(i);
            U hidden=tab.behind[s][i]&rest;
            if(hidden){
                int j=i>s?__builtin_ctzll(hidden):63-__builtin_clzll(hidden);
                if(type[j]==5||type[j]==tab.line[s][i])live|=bit(j);
            }
            U opp=live&side[player^1];
            if(opp&&type[i]==6){
                if(grad)trace.pop_back();
                return 0;
            }
            double replies=0;
            while(opp)replies+=action(s,next(opp),player^1,live,rest,depth-1);
            den+=gain[type[i]]*replies;
        }
        double x=weights[index]/den;
        if(grad)trace[pos]={index,int(trace.size()),x,gain[type[i]]/den};
        return x;
    }
    void reverse(int begin,int end,double lambda,double*g){
        for(int k=begin;k<end;){
            auto e=trace[k];double adj=lambda*e.x;g[e.id]+=adj;
            if(e.end>k+1)reverse(k+1,e.end,-adj*e.den,g);
            k=e.end;
        }
    }
    double forward(const Record&r,int roles,const double*w,int depth,double*g){
        weights=w;gain=tab.gain[r.n];grad=bool(g);
        std::fill_n(src,64,U(0));occ=side[0]=side[1]=0;
        double reserve=0,quiet=0,contact=1;
        for(int a=0;a<r.n;a++){
            int i=r.src[a],p=owner[i]=r.token[i]>6,t=type[i]=r.token[i]-6*p;
            occ|=bit(i);side[p]|=bit(i);
            slot[i]=64*(i^(p?56:0))+(roles==2&&p?4096:0);
            for(U mask=r.targets[a];mask;)src[next(mask)]|=bit(i);
            reserve+=(p?-1:1)*tab.c[r.n][t];
        }
        trace.clear();
        for(int a=0;a<r.n;a++){
            int i=r.src[a],p=owner[i],before=int(trace.size());
            double group=1;
            for(U mask=r.targets[a]&~occ;mask;){
                int s=next(mask);
                group+=action(s,i,p,src[s],occ,depth);
            }
            quiet+=(p?-1:1)*std::log(group);
            if(grad)reverse(before,int(trace.size()),(p?-1.:1.)/group,g);
        }
        trace.clear();
        for(U target=side[1];target;){
            int s=next(target);if(type[s]==6)continue;
            int low=int(trace.size());
            for(U attacks=src[s]&side[0];attacks;){
                int i=next(attacks),k=int(trace.size());
                double add=gain[type[s]]*action(s,i,0,src[s],occ,depth);
                contact+=add;
                if(grad&&int(trace.size())>k)trace[k].x=add;
            }
        }
        if(grad)reverse(0,int(trace.size()),1./contact,g);
        return reserve*L2+quiet+std::log(contact);
    }
};
}
extern "C" double admit(const Record*data,const int*ids,int n,int roles,const double*w,int depth,double*pred,double*dw){
    Tree f;std::vector<double>g(roles*4096);
    int C=4096*roles;double loss=0;
    const double scale=1./(4*1.75*L2);
    if(dw)std::fill_n(dw,C,0.);
    for(int j=0;j<n;j++){
        const auto&r=data[ids[j]];
        auto z=f.forward(r,roles,w,depth,dw?g.data():nullptr);
        if(pred)pred[j]=z;
        if(!dw)continue;
        double x=scale*z,y=1./(1.+std::exp(-r.cp/400.)),d=(1./(1.+std::exp(-x))-y)*scale/n;
        loss+=std::max(x,0.)-x*y+std::log1p(std::exp(-std::abs(x)));
        // Sparse contributions are added via the entries touched on this board.
        for(int a=0;a<r.n;a++){
            int i=r.src[a],p=f.owner[i],offset=f.slot[i];
            U all=r.targets[a];
            for(;all;){
                int k=offset+(next(all)^(p?56:0));
                dw[k]+=d*g[k];g[k]=0.;
            }
        }
        // X-ray origins can reach a target that was not in the initial graph.
        for(int a=0;a<r.n;a++){
            int i=r.src[a],t=f.type[i];
            if(t>=3&&t<=5){
                int start=f.slot[i];
                for(int k=start;k<start+64;k++){
                    dw[k]+=d*g[k];g[k]=0.;
                }
            }
        }
    }
    return loss/n;
}

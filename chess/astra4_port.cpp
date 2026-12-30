// SPDX-License-Identifier: GPL-3.0-or-later
// Clifford port wave. Eight independent channels per SIMD register.
// The even algebra is written as a pair of complex amplitudes (see report).
#include "astra4_record.h"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cassert>
namespace {
using V=__m256;
struct C { V x,y; };
struct F { C u,v; };
struct Gate {V c,s,d;};
struct Edge {int src,dst,a,b;float x,y;};
constexpr int ROWS=1001, LOCAL=248, MAXLOOP=32;
constexpr int MAXE=32*27; // at most 27 geometric targets per chessman
inline V fill(float a){return _mm256_set1_ps(a);}
inline V sq(V a){return a*a;}
inline V dot(C a,C b){return a.x*b.x+a.y*b.y;}
inline V dot(F a,F b){return dot(a.u,b.u)+dot(a.v,b.v);}
inline C operator+(C a,C b){return {a.x+b.x,a.y+b.y};}
inline C operator-(C a,C b){return {a.x-b.x,a.y-b.y};}
inline C operator*(V k,C a){return {k*a.x,k*a.y};}
inline C rot(Edge e, C a){return {e.x*a.x-e.y*a.y,e.y*a.x+e.x*a.y};}
inline C inv(Edge e, C a){return {e.x*a.x+e.y*a.y,e.x*a.y-e.y*a.x};}
inline float sum(V a){alignas(32) float f[8];_mm256_store_ps(f,a);float r=0;for(float x:f)r+=x;return r;}
inline V load(const float* p){return _mm256_loadu_ps(p);}
inline void add(float *p,V g){_mm256_storeu_ps(p,load(p)+g);}
struct Graph {
    Edge e[MAXE];
    int N=0, nf=0, nt=0, feature[512],target[64];
    int in[2][64]{}, degree[64]{};
    float invdeg[64]{};
    void one(int j){feature[nf++]=j;}
    Graph(const Record& r, bool counts, int coin){
        one(0);
        for(int i=0;i<r.n;i++){
            int a=r.src[i],p=r.token[a]-1;
            one(1+p);
            one(13+12*p+a/8);
            one(13+12*p+8+std::min(a%8,7-a%8));
            for(uint64_t mask=r.targets[i];mask;mask&=mask-1){
                int b=__builtin_ctzll(mask);
                int x=b%8-a%8,y=b/8-a/8;
                float z=1/std::sqrt(float(x*x+y*y));
                if(coin==3){x=1;y=0;z=1;}
                // weights indexed by piece-square, attacker/victim identity & destination
                e[N++]={a,b,p*64+a,768+p*13+r.token[b],x*z,y*z};
                degree[a]++;degree[b]++;
                in[p>=6][b]++;
            }
        }
        for(int k=0;k<4;k++)if(r.rights&(1<<k))one(157+k);
        if(r.ep<64)one(161+r.ep%8);
        if(r.check)one(169);
        for(int i=0;i<64;i++){
            if(degree[i])invdeg[i]=1.f/degree[i];
            if(in[0][i]+in[1][i])target[nt++]=i;
            if(counts)for(int b=0;b<2;b++)for(int j=0;j<std::min(in[b][i],3);j++)
                one(170+6*r.token[i]+3*b+j);
        }
        assert(nf<=512 && N<=MAXE);
    }
};
// Orthogonal scattering. 0=Grover reflection, 1=no exchange, 2=phase i on deviations,
// 3=Grover with directions removed, 4=separate incoming and outgoing port stars.
inline void scatter(const Graph& G, const F* src, F* dst,int coin, bool adj=false){
    if(coin==1){if(src!=dst)std::memcpy(dst,src,G.N*sizeof(F));return;}
    C m[64]{},v[64]{};
    bool split=coin==4;
    auto t=split?v:m;
    for(int j=0;j<G.N;j++){
        auto& e=G.e[j];m[e.src]=m[e.src]+src[j].u;t[e.dst]=t[e.dst]+src[j].v;
    }
    for(int i=0;i<64;i++){
        if(split){
            int b=G.in[0][i]+G.in[1][i],a=G.degree[i]-b;
            m[i]=fill(a?2.f/a:0)*m[i];t[i]=fill(b?2.f/b:0)*t[i];
        }else m[i]=fill((coin==2?1.f:2.f)*G.invdeg[i])*m[i];
    }
    for(int j=0;j<G.N;j++){
        auto& e=G.e[j]; auto a=m[e.src],b=t[e.dst];auto p=src[j];
        if(coin==2){
            auto u=p.u-a,h=p.v-b;
            dst[j]={a+(adj?C{u.y,-u.x}:C{-u.y,u.x}),b+(adj?C{h.y,-h.x}:C{-h.y,h.x})};
        }else dst[j]={a-p.u,b-p.v};
    }
}
struct alignas(32) Memory {
    Gate gs[MAXE];
    F save[3][MAXE], buf[MAXE],tmp[MAXE];
    V factor[3];
    V intensity[64];
};
thread_local Memory packs[8];
thread_local int pack;
inline V energy(const F* h,int n){
    V en{};
    for(int i=0;i<n;i++)en+=dot(h[i],h[i]);
    return en;
}
inline float read(const Record&r,const Graph&G,int width,const float*weights,const F*h,V*I){
    std::memset(I,0,64*sizeof(V));
    for(int i=0;i<G.N;i++)I[G.e[i].dst]+=dot(h[i].v,h[i].v);
    V val{};
    for(int j=0;j<G.nt;j++){
        int s=G.target[j]; V u=I[s]/(1.f+I[s]);
        val+=u*load(weights+width*(988+r.token[s]));
    }
    return sum(val);
}
// All channels in a board use the same sigma. Normalize by channel and board, never by target.
inline void forward(const Record&r,const Graph&G,int width,const float*w,int sigma,int coin,int loops,
                    bool train,float* z, float* err,float* unscaled){
    auto& M=packs[pack];
    for(int i=0;i<G.N;i++){
        auto e=G.e[i];
        V x=load(w+e.a*width)+load(w+e.b*width)+load(w+(924+e.dst)*width);
        V q=fill(1.f)/_mm256_sqrt_ps(1.f+x*x);
        V a=.5f*x*q, invd=fill(1.f)/(1.f+float(sigma)*a*a);
        M.gs[i]={2.f*invd-1.f,2.f*a*invd,q*q*q*invd};
        M.buf[i]={{fill(1),V{}},{V{},V{}}};
    }
    for(int k=0;k<loops;k++){
        F*h=train?M.save[k]:M.tmp;
        V norm{};
        for(int i=0;i<G.N;i++){
            auto e=G.e[i];auto g=M.gs[i];F p=M.buf[i];
            h[i]={g.c*p.u-(float(sigma)*g.s)*inv(e,p.v),g.c*p.v+g.s*rot(e,p.u)};
            norm+=dot(h[i],h[i]);
        }
        V f=_mm256_sqrt_ps(fill(G.N)/norm);
        if(train)M.factor[k]=f;
        for(int i=0;i<G.N;i++){h[i].u=f*h[i].u;h[i].v=f*h[i].v;}
        if(err){
            V ratio=energy(h,G.N)/float(G.N);
            for(int j=0;j<8;j++){
                err[k]=std::max(err[k],std::abs(std::sqrt(ratio[j])-1.f));
                unscaled[k]+=1.f/(width*f[j]);
            }
        }
        if(!train||k+1==loops)z[k]+=read(r,G,width,w,h,M.intensity);
        if(k+1<loops)scatter(G,h,M.buf,coin);
    }
}
inline void backward(const Record&r,const Graph&G,int width,const float*w,float*dw,int sigma,int coin,
                     int loops,float dz){
    auto&M=packs[pack];
    for(int j=0;j<G.nt;j++){
        int s=G.target[j],idx=width*(988+r.token[s]);V t=M.intensity[s];
        add(dw+idx,dz*(t/(1.f+t)));
        M.intensity[s]=fill(2*dz)*load(w+idx)/sq(1.f+t);
    }
    for(int i=0;i<G.N;i++)M.buf[i]={C{},M.intensity[G.e[i].dst]*M.save[loops-1][i].v};
    for(int k=loops-1;k>=0;k--){
        F*h=M.save[k]; V radial{};
        for(int i=0;i<G.N;i++)radial+=dot(M.buf[i],h[i]);
        radial/=float(G.N);
        for(int i=0;i<G.N;i++){
            auto e=G.e[i];auto g=M.gs[i];F p=M.buf[i];
            auto u=p.u-radial*h[i].u,v=p.v-radial*h[i].v;
            // d exp(theta J) / d theta = J exp(theta J)
            V dx=g.d*(dot(v,rot(e,h[i].u))-float(sigma)*dot(u,inv(e,h[i].v)));
            add(dw+width*e.a,dx);add(dw+width*e.b,dx);add(dw+width*(924+e.dst),dx);
            if(k){
                M.tmp[i]={M.factor[k]*(g.c*u+g.s*inv(e,v)),
                          M.factor[k]*(g.c*v-(float(sigma)*g.s)*rot(e,u))};
            }
        }
        if(k)scatter(G,M.tmp,M.buf,coin,true);
    }
}
}
extern "C" double batch(const Record*data,const int*ids,int n,const float*w,float*dw,int width,
                       int sigma,int coin,int loops,int counts,float* all,float* err,float* raw){
    assert(loops>0 && loops<=MAXLOOP && (!dw||loops<=3) && width%8==0 && width<=64);
    double loss=0;
    if(dw)std::memset(dw,0,(LOCAL+ROWS*width)*sizeof(float));
    for(int j=0;j<n;j++){
        auto&r=data[ids[j]]; Graph G(r,counts,coin);
        double b=0;float z[MAXLOOP];
        for(int a=0;a<G.nf;a++)b+=w[G.feature[a]];
        std::fill(z,z+loops,b);
        for(int c=0;c<width;c+=8){pack=c/8;forward(r,G,width,w+LOCAL+c,sigma,coin,loops,dw,z,err,raw);}
        if(all)std::copy(z,z+loops,all+j*loops);
        if(!dw)continue;
        double y=1./(1+std::exp(-r.cp/400.)),x=z[loops-1];
        loss+=std::max(x,0.)-x*y+std::log1p(std::exp(-std::abs(x)));
        float dz=float((1./(1+std::exp(-x))-y)/n);
        for(int a=0;a<G.nf;a++)dw[G.feature[a]]+=dz;
        for(int c=0;c<width;c+=8){
            pack=c/8;
            int offset=LOCAL+c;
            backward(r,G,width,w+offset,dw+offset,sigma,coin,loops,dz);
        }
    }
    return loss/n;
}

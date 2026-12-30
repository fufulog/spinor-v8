// SPDX-License-Identifier: GPL-3.0-or-later
// Fractional-time subdivision for the separated star walk (coin 4).
// This includes the port implementation in a separate library, not in its original binary.
#include "astra4_port.cpp"
#include <vector>
extern "C" void span(const Record*data,const int*ids,int n,const float*w,int width,int s,int loops,int branch,float* z){
    float f=3.f/loops;
    float cr=std::cos(M_PI*f),sr=branch*std::sin(M_PI*f);
    if(loops==3)cr=-1,sr=0;
    for(int j=0;j<n;j++){
        auto&r=data[ids[j]];Graph G(r,true,4);
        double base=0;for(int k=0;k<G.nf;k++)base+=w[G.feature[k]];
        float val=base;
        for(int c=0;c<width;c+=8){
            auto&M=packs[c/8]; auto ww=w+LOCAL+c;
            for(int i=0;i<G.N;i++){
                auto e=G.e[i];
                V x=load(ww+e.a*width)+load(ww+e.b*width)+load(ww+(924+e.dst)*width);
                V a=.5f*f*x*(fill(1.f)/_mm256_sqrt_ps(1.f+x*x));
                V invd=fill(1.f)/(1.f+float(s)*a*a);
                M.gs[i]={2.f*invd-1.f,2.f*a*invd,V{}};
                M.buf[i]={{fill(1),V{}},{V{},V{}}};
            }
            for(int k=0;k<loops;k++){
                F*h=M.tmp;V norm{};
                for(int i=0;i<G.N;i++){
                    auto e=G.e[i];auto g=M.gs[i];F p=M.buf[i];
                    h[i]={g.c*p.u-(float(s)*g.s)*inv(e,p.v),g.c*p.v+g.s*rot(e,p.u)};
                    norm+=dot(h[i],h[i]);
                }
                V scale=_mm256_sqrt_ps(fill(G.N)/norm);
                for(int i=0;i<G.N;i++){h[i].u=scale*h[i].u;h[i].v=scale*h[i].v;}
                if(k==loops-1){val+=read(r,G,width,ww,h,M.intensity);break;}
                scatter(G,h,M.buf,4);
                if(loops!=3)for(int i=0;i<G.N;i++){
                    // Recover projection via mean(h, Grover(h)). Rotate its complement.
                    auto part=[&](C x,C y){
                        C dc=fill(.5f)*(x-y);
                        return x-dc+fill(cr)*dc+fill(sr)*C{-dc.y,dc.x};
                    };
                    M.buf[i]={part(h[i].u,M.buf[i].u),part(h[i].v,M.buf[i].v)};
                }
            }
        }
        z[j]=val;
    }
}

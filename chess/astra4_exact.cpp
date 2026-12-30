// SPDX-License-Identifier: GPL-3.0-or-later
// A fixed exact spatial evolution, differentiable source and nonlinear readout.
#define batch unused_port_batch
#include "astra4_port.cpp"
#undef batch
extern "C" void encode_source(const Record*R,const int*ids,int n,int C,const float*w,float*X,float*aux,float*base){
    for(int j=0;j<n;++j){
        auto&r=R[ids[j]];Graph G(r,1,0);
        double v=0.;for(int k=0;k<G.nf;++k)v+=w[G.feature[k]];
        base[j]=v;
        for(int i=0;i<64;i++){
            float a=float(G.in[0][i])/(1+G.in[0][i]),b=float(G.in[1][i])/(1+G.in[1][i]);
            aux[128*j+2*i]=a;aux[128*j+2*i+1]=b;
            int t=r.token[i];
            for(int c=0;c<C;c+=8){
                auto p=w+LOCAL+c;
                V x=load(p+(64*t+i)*C)+a*(load(p+(832+i)*C)+load(p+(960+t)*C))
                           +b*(load(p+(896+i)*C)+load(p+(973+t)*C));
                _mm256_storeu_ps(X+C*(64*j+i)+c,x);
            }
        }
    }
}
extern "C" double detector(const Record*R,const int*ids,int n,int C,int blades,const float*w,float*X,
                     float*Y,float*base,float*dw,float*normerr){
    const bool train=dw!=nullptr;
    if(train)std::fill_n(dw,LOCAL+999*C,0.f);
    double loss=0.;
    for(int j=0;j<n;++j){
        auto&r=R[ids[j]];V z{},I[4][64],gain[4],total[4];
        for(int c=0;c<C;c+=8){
            auto x=X+64*j*C+c;auto y=Y+64*blades*j*C+c;
            V raw{},sumx{};
            for(int i=0;i<64;i++){
                sumx+=sq(load(x+i*C));
                V s{};for(int q=0;q<blades;q++)s+=sq(load(y+(i+64*q)*C));
                I[c/8][i]=s;raw+=s;
            }
            V g=sumx/raw;gain[c/8]=g;total[c/8]=raw;
            V norm{};
            for(int i=0;i<64;i++){
                V a=g*I[c/8][i];norm+=a;
                z+=load(w+LOCAL+(986+r.token[i])*C+c)*(a/(1.f+a));
            }
            if(normerr){
                V e=norm/sumx-1.f;alignas(32)float tmp[8];
                _mm256_store_ps(tmp,e);
                for(float t:tmp)*normerr=std::max(*normerr,std::abs(t));
            }
        }
        float score=base[j]+=sum(z);
        if(train){
            double target=1./(1+std::exp(-r.cp/400.));
            loss+=std::max(0.f,score)-target*score+std::log1p(std::exp(-std::abs(double(score))));
            float d=base[j]=float((1./(1.+std::exp(-double(score)))-target)/n);
            for(int c=0;c<C;c+=8){
                auto x=X+64*j*C+c;auto y=Y+64*blades*j*C+c;
                V g=gain[c/8],avg{},q[64];
                for(int i=0;i<64;i++){
                    V a=g*I[c/8][i];
                    int k=LOCAL+(986+r.token[i])*C+c;
                    add(dw+k,d*(a/(1.f+a)));
                    q[i]=d*load(w+k)/sq(1.f+a);
                    avg+=q[i]*I[c/8][i];
                }
                avg/=total[c/8];
                for(int i=0;i<64;i++){
                    _mm256_storeu_ps(x+i*C,2.f*avg*load(x+i*C));
                    V back=2.f*g*(q[i]-avg);
                    for(int h=0;h<blades;h++){
                        auto p=y+(i+64*h)*C;
                        _mm256_storeu_ps(p,back*load(p));
                    }
                }
            }
        }
    }
    return loss/n;
}
extern "C" void reverse_source(const Record*R,const int*ids,int n,int C,const float*X,const float*V0,
                              const float*aux,const float*base,float*dw){
    for(int j=0;j<n;++j){
        auto&r=R[ids[j]];Graph G(r,1,0);
        for(int k=0;k<G.nf;k++)dw[G.feature[k]]+=base[j];
        for(int i=0;i<64;i++){
            float a=aux[128*j+2*i],b=aux[128*j+2*i+1];
            int t=r.token[i];
            for(int c=0;c<C;c+=8){
                auto p=dw+LOCAL+c;
                V h=load(X+C*(64*j+i)+c)+load(V0+C*(64*j+i)+c);
                add(p+(64*t+i)*C,h);
                add(p+(832+i)*C,a*h);add(p+(960+t)*C,a*h);
                add(p+(896+i)*C,b*h);add(p+(973+t)*C,b*h);
            }
        }
    }
}

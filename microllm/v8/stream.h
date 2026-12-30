// Single-stream autoregressive CPU decoder for the small and wide A cores.
// IEEE FP16 files expand once to float32. No training or prefix recomputation.
#pragma once
#include "model.h"
#include "simd.h"
#include "compiled.h"
#include "transport.h"
typedef struct {
    Model desc;
    float *p;
    float omega[MAX_ADH],gamma[ANL][MAX_AH],beta[ANL][MAX_AH];
} ACore;
typedef struct {
    uint64_t pos,history;
    float *kv; // [layer, time mod 128, (kr,ki,vr,vi), width]
} AStream;
typedef struct {
    const Program *pm;
    const Compiled *read;
    int guarded;
    double odds;
} AExpert;
static inline size_t a_kv_bytes(const ACore *a){
    return (size_t)ANL*AT*4*a->desc.m.D*sizeof(float);
}
static inline void stream_init(AStream *s,const ACore *a){
    *s=(AStream){.kv=aligned_alloc(64,a_kv_bytes(a))};assert(s->kv);
}
static inline void stream_reset(AStream *s){s->pos=0;s->history=0;}
static inline void core_init(ACore *core,const Model *desc,const float *weights){
    *core=(ACore){.desc=*desc};const ALayout *m=&desc->m;
    float *p=malloc(desc->np*4);assert(p);memcpy(p,weights,desc->np*4);core->p=p;
    const int D=m->D,F=m->F;
    for(int i=0;i<m->Dh;i++)core->omega[i]=powf(1000.f,-(float)i/(float)m->Dh);
    for(int l=0;l<ANL;l++){
        for(int h=0;h<m->H;h++){
            core->gamma[l][h]=.05f*softplusf(p[m->L[l].loc_gamma+h]);
            core->beta[l][h]=softplusf(p[m->L[l].loc_beta+h]);
        }
        size_t sq[]={m->L[l].wqr,m->L[l].wqi,m->L[l].wkr,m->L[l].wki,
                     m->L[l].wvr,m->L[l].wvi,m->L[l].wor,m->L[l].woi};
        for(int j=0;j<8;j++)flip(p+sq[j],D,D);
        size_t large[]={m->L[l].w1r,m->L[l].w1i,m->L[l].w2r,m->L[l].w2i};
        for(int j=0;j<4;j++)flip(p+large[j],F,D);
        flip(p+m->L[l].w3r,D,F);flip(p+m->L[l].w3i,D,F);
    }
    flip(p+m->emb_r,AVOC,D);flip(p+m->emb_i,AVOC,D);
}
static void stream_step(const ACore *a,AStream *s,uint8_t tok,float *restrict z){
    const ALayout *m=&a->desc.m;const float *p=a->p;
    int D=m->D,H=m->H,F=m->F,Dh=m->Dh;
    float xr[MAX_AD],xi[MAX_AD],r[MAX_AD],i[MAX_AD],cs[MAX_ADH],sn[MAX_ADH];
    uint64_t t=s->pos;
    assert(t<16777216ULL);
    for(int k=0;k<Dh;k++){cs[k]=cosf(a->omega[k]*(float)t);sn[k]=-sinf(a->omega[k]*(float)t);}
    for(int d=0;d<D;d++){xr[d]=p[m->emb_r+d*AVOC+tok];xi[d]=p[m->emb_i+d*AVOC+tok];}
    for(int l=0;l<ANL;l++){
        const typeof(m->L[0]) *u=&m->L[l];
        float *base=s->kv+(size_t)l*AT*4*D;
        float *kr=base+(t&(AT-1))*4*D,*ki=kr+D,*vr=ki+D,*vi=vr+D;
        float qr[MAX_AD],qi[MAX_AD],ar[MAX_AD]={0},ai[MAX_AD]={0};
        stream_norm(xr,xi,p+u->n1,r,i,D);
        stream_linear(p+u->wqr,p+u->wqi,r,i,qr,qi,D,D);
        stream_linear(p+u->wkr,p+u->wki,r,i,kr,ki,D,D);
        stream_linear(p+u->wvr,p+u->wvi,r,i,vr,vi,D,D);
        for(int h=0;h<H;h++){
            int b=h*Dh;float nq=0,nk=0;
            for(int d=b;d<b+Dh;d++){
                nq+=qr[d]*qr[d]+qi[d]*qi[d];nk+=kr[d]*kr[d]+ki[d]*ki[d];
            }
            float iq=1.f/sqrtf(nq+1e-6f),ik=1.f/sqrtf(nk+1e-6f);
            for(int k=0;k<Dh;k++){
                int j=b+k;
                float x=qr[j]*iq,y=qi[j]*iq,v=kr[j]*ik,w=ki[j]*ik;
                qr[j]=x*cs[k]-y*sn[k];qi[j]=x*sn[k]+y*cs[k];
                kr[j]=v*cs[k]-w*sn[k];ki[j]=v*sn[k]+w*cs[k];
            }
            int n=t+1<AT?(int)t+1:AT,first=(int)((t+1-n)&(AT-1));
            float sc[AT],sink=p[u->loc_sink+h],mx=sink,gn=p[u->loc_gain+h];
            for(int pos=0;pos<n;pos++){
                const float *key=base+((first+pos)&(AT-1))*4*D+b;
                float dot=0;
                for(int k=0;k<Dh;k++)dot+=qr[b+k]*key[k]+qi[b+k]*key[D+k];
                sc[pos]=a->beta[l][h]*dot-a->gamma[l][h]*(float)(n-1-pos);
                if(sc[pos]>mx)mx=sc[pos];
            }
            float den=expf(sink-mx);
            for(int pos=0;pos<n;pos++){sc[pos]=expf(sc[pos]-mx);den+=sc[pos];}
            float inv=1.f/den;
            for(int pos=0;pos<n;pos++){
                float w=sc[pos]*inv*gn;
                const float *v=base+((first+pos)&(AT-1))*4*D+2*D+b;
                #pragma omp simd
                for(int k=0;k<Dh;k++){ar[b+k]+=w*v[k];ai[b+k]+=w*v[D+k];}
            }
        }
        stream_linear(p+u->wor,p+u->woi,ar,ai,r,i,D,D);
        for(int d=0;d<D;d++){xr[d]+=r[d];xi[d]+=i[d];}
        stream_norm(xr,xi,p+u->n2,r,i,D);
        float gr[MAX_AF],gi[MAX_AF],br[MAX_AF],bi[MAX_AF];
        stream_linear(p+u->w1r,p+u->w1i,r,i,gr,gi,F,D);
        stream_linear(p+u->w2r,p+u->w2i,r,i,br,bi,F,D);
        for(int j=0;j<F;j++){gr[j]=gr[j]*sigmoidf(gr[j])*br[j];gi[j]=gi[j]*sigmoidf(gi[j])*bi[j];}
        stream_linear(p+u->w3r,p+u->w3i,gr,gi,r,i,D,F);
        for(int d=0;d<D;d++){xr[d]+=r[d];xi[d]+=i[d];}
    }
    stream_norm(xr,xi,p+m->norm_f,r,i,D);
    for(int o=0;o<AVOC;o+=16){
        float v[16]={0};
        for(int d=0;d<D;d++){
            const float *a0=p+m->emb_r+d*AVOC+o,*b0=p+m->emb_i+d*AVOC+o;
            #pragma omp simd
            for(int k=0;k<16;k++)v[k]+=a0[k]*r[d]+b0[k]*i[d];
        }
        memcpy(z+o,v,sizeof v);
    }
    s->history=push8(s->history,tok);s->pos++;
}
static inline void inject_a(const ACore *a,const AStream *s,const AExpert *port8,float *z){
    if(port8->pm){
        Correction c;pread8(port8->pm,s->history,&c);papply(&c,z,a->p[a->desc.gate],0);
    }else if(port8->read)readout(port8->read,s->history,z,0);
}

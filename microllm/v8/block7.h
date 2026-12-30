// Known-input prefill for the immutable 6L model. 16 independent positions
// share reads from the exact causal window. This is not autoregressive decode.
#pragma once
#include "../v7/spinor_cpu.h"
enum { BN=16 };
typedef struct {
    C2 left[CD],right[CD],depth[CD],v0[CD];
    float ngp1r[CD],ngp1i[CD],ngpor[CD],ngpoi[CD];
} Trajectory;
typedef struct {float r[CD],i[CD];} BlockVec;
typedef struct {float r[CF],i[CF];} BlockFF;
typedef struct {float qr[CDH][BN],qi[CDH][BN];C2 nonlocal[BN][CDH];} HeadBlock;
// Reuse each complex matrix element across queries. Keep the original
// reduction order on each token. K/V and mixing still use chronological time.
static __attribute__((noinline)) void block_linear(const float *restrict wr,const float *restrict wi,
                    const void *vx,void *vy,int I,int O){
    const float (*restrict x)[2][I]=vx;
    float (*restrict y)[2][O]=vy;
    float xr[CF][BN],xi[CF][BN];
    assert(I<=CF&&O<=CF);
    for(int q=0;q<BN;q++)for(int k=0;k<I;k++){
        xr[k][q]=x[q][0][k];xi[k][q]=x[q][1][k];
    }
    for(int o=0;o<O;o++){
        float re[BN]={0},im[BN]={0};
        for(int k=0;k<I;k++){
            float r=wr[o*I+k],i=wi[o*I+k];
            #pragma omp simd
            for(int q=0;q<BN;q++){
                re[q]+=r*xr[k][q]-i*xi[k][q];
                im[q]+=r*xi[k][q]+i*xr[k][q];
            }
        }
        for(int q=0;q<BN;q++){y[q][0][o]=re[q];y[q][1][o]=im[q];}
    }
}
static __attribute__((noinline)) void block_attention(const CState *s,const CLayer *a,
                 const HeadBlock *b,int l,int h,int pos,BlockVec out[BN]){
    float peak[BN],den[BN],g[BN];
    float yr[BN][CDH]={{0}},yi[BN][CDH]={{0}};
    int mask=s->kv_cap-1,lw=s->max_loc_w;
    size_t base=((size_t)l*CH+h)*s->kv_cap;
    for(int q=0;q<BN;q++){peak[q]=a->sink[h];den[q]=1;g[q]=s->G[base+((pos+q)&mask)];}
    if(a->gain[h]!=0)for(int j=pos+1>lw?pos+1-lw:0;j<pos+BN;j++){
        size_t idx=base+(j&mask);
        const float *kr=s->kr+idx*CDH,*ki=s->ki+idx*CDH;
        const float *vr=s->vr+idx*CDH,*vi=s->vi+idx*CDH;
        float dot[BN]={0};
        for(int k=0;k<CDH;k++){
            #pragma omp simd
            for(int q=0;q<BN;q++)dot[q]+=b->qr[k][q]*kr[k]+b->qi[k][q]*ki[k];
        }
        int qlow=j>pos?j-pos:0,high=j+lw-pos<BN?j+lw-pos:BN;
        for(int q=qlow;q<high;q++){
            float sc=a->beta[h]*dot[q]-(g[q]-s->G[idx]);
            if(sc>peak[q]){
                float v=expf(peak[q]-sc);peak[q]=sc;den[q]=den[q]*v+1;
                #pragma omp simd
                for(int k=0;k<CDH;k++){
                    yr[q][k]=yr[q][k]*v+vr[k];yi[q][k]=yi[q][k]*v+vi[k];
                }
            }else{
                float v=expf(sc-peak[q]);den[q]+=v;
                #pragma omp simd
                for(int k=0;k<CDH;k++){yr[q][k]+=v*vr[k];yi[q][k]+=v*vi[k];}
            }
        }
    }
    for(int q=0;q<BN;q++){
        float scale=a->gain[h]/den[q],s2=0;C2 y[CDH];
        for(int k=0;k<CDH;k++){
            y[k].r=b->nonlocal[q][k].r+scale*yr[q][k];y[k].i=b->nonlocal[q][k].i+scale*yi[q][k];
            s2+=c2_norm2(y[k]);
        }
        float inv=1.f/sqrtf(s2*(1.f/CDH)+1e-6f);
        for(int k=0;k<CDH;k++){
            int d=h*CDH+k;out[q].r[d]=y[k].r*a->hn[d]*inv;out[q].i[d]=y[k].i*a->hn[d]*inv;
        }
    }
}
static void block16(const CModel *m,CState *s,const uint8_t *inputs,float *all_logits){
    assert(!(s->pos&15)&&s->kv_cap>=s->max_loc_w+BN);
    int startpos=s->pos,kv_mask=s->kv_cap-1;
    Trajectory row[BN];BlockVec x[BN],Q[BN],K[BN],V[BN],Y[BN],mid[BN];
    BlockFF up[BN],gate[BN];HeadBlock heads[CH];
    for(int q=0;q<BN;q++){
        int tok=inputs[q];C2 *left=row[q].left,*right=row[q].right,*depth=row[q].depth;
        float ngp0r[CD],ngp0i[CD],*ngp1r=row[q].ngp1r,*ngp1i=row[q].ngp1i;
        float *ngpor=row[q].ngpor,*ngpoi=row[q].ngpoi;
        #include "v7_ngram.inc"
    }
    for(int l=0;l<CNL;l++){
        const CLayer *a=&m->L[l];
        for(int q=0;q<BN;q++){
            int pos=startpos+q;
            C2 *left=row[q].left,*right=row[q].right,*depth=row[q].depth;
            float *ngp1r=row[q].ngp1r,*ngp1i=row[q].ngp1i,*xr=x[q].r,*xi=x[q].i;
            #include "v7_start.inc"
        }
        block_linear(a->wqr,a->wqi,x,Q,CD,CD);
        block_linear(a->wkr,a->wki,x,K,CD,CD);
        block_linear(a->wvr,a->wvi,x,V,CD,CD);
        for(int q=0;q<BN;q++){
            int pos=startpos+q;
            C2 *v0=row[q].v0;
            float *xr=x[q].r,*xi=x[q].i,*qr=Q[q].r,*qi=Q[q].i,*kr=K[q].r,*ki=K[q].i,*vr=V[q].r,*vi=V[q].i;
            float ctrl_raw[CH],dg_raw[CH];
            #include "v7_heads.inc"
                for(int j=0;j<CDH;j++){
                    heads[h].qr[j][q]=rqh[j].r;heads[h].qi[j][q]=rqh[j].i;
                    heads[h].nonlocal[q][j]=c2_add(y0[j],y1[j]);
                }
            }
        }
        for(int h=0;h<CH;h++)block_attention(s,a,heads+h,l,h,startpos,Y);
        block_linear(a->wor,a->woi,Y,mid,CD,CD);
        for(int q=0;q<BN;q++){
            int pos=startpos+q;
            C2 *left=row[q].left,*right=row[q].right,x_in[CD];
            float *midr=mid[q].r,*midi=mid[q].i,*xr=x[q].r,*xi=x[q].i;
            #include "v7_ff.inc"
        }
        block_linear(a->w1r,a->w1i,x,up,CD,CF);
        block_linear(a->w2r,a->w2i,x,gate,CD,CF);
        for(int q=0;q<BN;q++)for(int j=0;j<CF;j++){
            float r=up[q].r[j],i=up[q].i[j];
            up[q].r[j]=r*c_sigmoid(r)*gate[q].r[j];up[q].i[j]=i*c_sigmoid(i)*gate[q].i[j];
        }
        block_linear(a->w3r,a->w3i,up,mid,CF,CD);
        for(int q=0;q<BN;q++)c_mix(row[q].left,row[q].right,mid[q].r,mid[q].i,&a->part[1].mix);
    }
    for(int q=0;q<BN;q++){
        int pos=startpos+q;float *logits=all_logits+q*CVOC;
        C2 *left=row[q].left,*right=row[q].right,*depth=row[q].depth;
        float *ngpor=row[q].ngpor,*ngpoi=row[q].ngpoi;
        float xr[CD],xi[CD];
        #include "v7_end.inc"
    }
    assert(s->pos==startpos+BN);
}

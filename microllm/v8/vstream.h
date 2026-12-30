// Stateful, single-token implementation of the rank-4/8 Spinor-V8 prototype.
// All learned parameters come from the original instrumented training kernel.
// Causal chunk ridge is updated by exact rank-one recurrences at chunk commits.
#pragma once
#ifndef CORE_V
#define CORE_V
#endif
#include "model.h"
#include "simd.h"
#include "compiled.h"
#include "transport.h"
typedef struct {
    Model model;float *p;
    float omega[VDH],gamma[VNL][VH],beta[VNL][VH],pole[VNL][VH][VEMA];
    Rotor2 rot[VNL][VH][VR_MAX/2];
} VCore;
typedef struct {float r[VDH],i[VDH];} C16;
typedef struct {
    C16 k[VT],v[VT];
} Attention8;
typedef struct {
    C16 v[VCONV];
} Convolution8;
typedef struct {
    float mr[VDH][VR_MAX],mi[VDH][VR_MAX];
    C16 ema[VEMA];
} Dynamics8;
#ifdef DOUBLE_RLS
typedef double RP;
#else
typedef float RP;
#endif
typedef struct {RP r[VDH][VDH],i[VDH][VDH];} RidgeMatrix;
typedef struct {
    RidgeMatrix P[VH],A[VH];
    C16 pending[VH][16];
    uint8_t labels[16];
} Ridge8;
typedef struct {
    uint64_t pos,history;
    uint8_t seen[VT];
    Dynamics8 dyn[VNL][VH];
    Attention8 local[VNL][VH/2];
    Convolution8 conv[VNL][VH/2];
    Ridge8 *ridge;
} VStream;
static void init_vcore(VCore *a,const Model *model,const float *weights){
    assert((model->flags&HYB)==HYB && ortho_uses_proj(model->flags));
    *a=(VCore){.model=*model};const VLayout *m=&a->model.m;
    float *p=malloc(model->np*4);assert(p);memcpy(p,weights,model->np*4);a->p=p;
    for(int j=0;j<VDH;j++)a->omega[j]=powf(1000.f,-(float)j/(float)VDH);
    for(int l=0;l<VNL;l++){
        const typeof(m->L[0]) *u=&m->L[l];
        for(int h=0;h<VH;h++){
            a->gamma[l][h]=.05f*softplusf(p[u->loc_gamma+h]);a->beta[l][h]=softplusf(p[u->loc_beta+h]);
            for(int j=0;j<VEMA;j++)a->pole[l][h][j]=sigmoidf(p[u->ema_a+h*VEMA+j]);
            for(int j=0;j<ortho_mode_r(model->flags)/2;j++)
                rotor_fwd(p+u->rot+(h*(VDH/2)+j)*6,&a->rot[l][h][j]);
        }
        size_t sq[]={u->wqr,u->wqi,u->wkr,u->wki,u->wvr,u->wvi,u->wor,u->woi};
        for(int k=0;k<8;k++)flip(p+sq[k],VD,VD);
        size_t expand[]={u->w1r,u->w1i,u->w2r,u->w2i};
        for(int k=0;k<4;k++)flip(p+expand[k],VF,VD);
        flip(p+u->w3r,VD,VF);flip(p+u->w3i,VD,VF);
    }
    flip(p+m->emb_r,VVOC,VD);flip(p+m->emb_i,VVOC,VD);
}
static void vstream_reset(VStream *s,const VCore *a){
    Ridge8 *old=s->ridge;
    memset(s,0,sizeof *s);s->ridge=old;
    if(a->model.flags&FL_BUS_RD){
        assert(s->ridge);memset(s->ridge,0,sizeof *s->ridge);
        for(int h=0;h<VH;h++){
            RP inv=(RP)(1./(.5+(double)softplusf(a->p[a->model.m.rd_rl+h])));
            for(int j=0;j<VDH;j++)s->ridge->P[h].r[j][j]=inv;
        }
    }
}
static VStream *new_vstream(const VCore *a){
    VStream *s=calloc(1,sizeof *s);assert(s);
    if(a->model.flags&FL_BUS_RD){s->ridge=calloc(1,sizeof(Ridge8));assert(s->ridge);}
    vstream_reset(s,a);return s;
}
static void free_vstream(VStream *s){free(s->ridge);free(s);}
static inline float inorm(const float *r,const float *i,int n){
    float sum=0;for(int j=0;j<n;j++)sum+=r[j]*r[j]+i[j]*i[j];
    return 1.f/sqrtf(sum+1e-6f);
}
static inline void unit16(const float *r,const float *i,C16 *v){
    float sc=inorm(r,i,VDH);
    for(int k=0;k<VDH;k++){v->r[k]=r[k]*sc;v->i[k]=i[k]*sc;}
}
static inline void rmatvec(const RidgeMatrix *p,const C16 *k,RP *yr,RP *yi){
    for(int r=0;r<VDH;r++){
        RP a=0,b=0;
        #pragma omp simd reduction(+:a,b)
        for(int j=0;j<VDH;j++){
            a+=p->r[r][j]*k->r[j]-p->i[r][j]*k->i[j];
            b+=p->r[r][j]*k->i[j]+p->i[r][j]*k->r[j];
        }
        yr[r]=a;yi[r]=b;
    }
}
// P=G^-1 and A=B P. g=P k, nu=1+k^H g. Both updates use the pre-write state.
static inline void rwrite(RidgeMatrix *P,RidgeMatrix *A,const C16 *key,const C16 *value){
    RP gr[VDH],gi[VDH],ar[VDH],ai[VDH];rmatvec(P,key,gr,gi);rmatvec(A,key,ar,ai);
    RP nu=1;for(int k=0;k<VDH;k++)nu+=gr[k]*key->r[k]+gi[k]*key->i[k];
    assert(isfinite(nu)&&nu>.999f);
    RP inv=1/nu;
    for(int r=0;r<VDH;r++){
        RP dr=(value->r[r]-ar[r])*inv,di=(value->i[r]-ai[r])*inv;
        RP pr=gr[r]*inv,pi=gi[r]*inv;
        #pragma omp simd
        for(int j=0;j<VDH;j++){
            A->r[r][j]+=dr*gr[j]+di*gi[j];
            A->i[r][j]+=di*gr[j]-dr*gi[j];
            P->r[r][j]-=pr*gr[j]+pi*gi[j];
            P->i[r][j]-=pi*gr[j]-pr*gi[j];
        }
    }
}
static void commit16(const VCore *a,Ridge8 *s){
    const VLayout *m=&a->model.m;
    for(int h=0;h<VH;h++)for(int j=0;j<16;j++){
        C16 value;int tok=s->labels[j];
        for(int k=0;k<VDH;k++){
            int d=h*VDH+k;
            value.r[k]=a->p[m->emb_r+d*VVOC+tok];
            value.i[k]=a->p[m->emb_i+d*VVOC+tok];
        }
        rwrite(&s->P[h],&s->A[h],&s->pending[h][j],&value);
    }
}
static inline void delta_step(Dynamics8 *s,int rd,const Rotor2 *rot,const C16 *k,const C16 *q,
                              const C16 *v,float control,float scale,C16 *out){
    float kr[VR_MAX],ki[VR_MAX],qr[VR_MAX],qi[VR_MAX];
    float ik=inorm(k->r,k->i,rd),iq=inorm(q->r,q->i,rd);
    for(int j=0;j<rd;j++){kr[j]=ik*k->r[j];ki[j]=ik*k->i[j];qr[j]=iq*q->r[j];qi[j]=iq*q->i[j];}
    for(int r=0;r<VDH;r++){
        float ar[VR_MAX],ai[VR_MAX];float *mr=s->mr[r],*mi=s->mi[r];
        for(int j=0;j<rd;j+=2){
            const Rotor2 *u=rot+j/2;
            float x=mr[j],y=mi[j],z=mr[j+1],w=mi[j+1];
            ar[j]=(x*u->r00r-y*u->r00i)+(z*u->r10r-w*u->r10i);
            ai[j]=(x*u->r00i+y*u->r00r)+(z*u->r10i+w*u->r10r);
            ar[j+1]=(x*u->r01r-y*u->r01i)+(z*u->r11r-w*u->r11i);
            ai[j+1]=(x*u->r01i+y*u->r01r)+(z*u->r11i+w*u->r11r);
        }
        float cr=0,ci=0;
        for(int j=0;j<rd;j++){cr+=ar[j]*kr[j]-ai[j]*ki[j];ci+=ar[j]*ki[j]+ai[j]*kr[j];}
        float dr=v->r[r]-cr,di=v->i[r]-ci,yr=0,yi=0;
        for(int j=0;j<rd;j++){
            mr[j]=ar[j]+control*(dr*kr[j]+di*ki[j]);
            mi[j]=ai[j]+control*(di*kr[j]-dr*ki[j]);
            yr+=mr[j]*qr[j]-mi[j]*qi[j];yi+=mr[j]*qi[j]+mi[j]*qr[j];
        }
        out->r[r]=scale*yr;out->i[r]=scale*yi;
    }
}
static inline void poles8(Dynamics8 *s,const float *a,const float *w,const C16 *v,C16 *out){
    for(int k=0;k<VEMA;k++){
        C16 *old=s->ema+k;float step=a[k],keep=1-step,amp=w[k];
        #pragma omp simd
        for(int j=0;j<VDH;j++){
            old->r[j]=keep*old->r[j]+step*v->r[j];
            old->i[j]=keep*old->i[j]+step*v->i[j];
            out->r[j]+=amp*old->r[j];out->i[j]+=amp*old->i[j];
        }
    }
}
static inline void rotate16(const C16 *x,const float *cs,const float *sn,C16 *out){
    for(int j=0;j<VDH;j++){
        out->r[j]=x->r[j]*cs[j]-x->i[j]*sn[j];out->i[j]=x->r[j]*sn[j]+x->i[j]*cs[j];
    }
}
static inline void accum16(C16 *out,const C16 *v,float w){
    #pragma omp simd
    for(int j=0;j<VDH;j++){out->r[j]+=w*v->r[j];out->i[j]+=w*v->i[j];}
}
static inline void convolve16(Convolution8 *a,int t,const float *cw,const C16 *v,C16 *out){
    a->v[t&(VCONV-1)]=*v;
    for(int k=0;k<VCONV&&k<=t;k++)accum16(out,&a->v[(t-k)&(VCONV-1)],cw[k]);
}
static inline void attention8(Attention8 *a,int t,const C16 *q,const C16 *k,const C16 *v,
                              float gamma,float beta,float sink,float gain,C16 *out){
    int slot=t&(VT-1);a->k[slot]=*k;a->v[slot]=*v;
    int n=t+1<VT?t+1:VT,first=t+1-n;
    float sc[VT],mx=sink;
    for(int j=0;j<n;j++){
        const C16 *key=&a->k[(first+j)&(VT-1)];
        float dot=0;
        for(int b=0;b<VDH;b++)dot+=q->r[b]*key->r[b]+q->i[b]*key->i[b];
        sc[j]=beta*dot-gamma*(float)(n-1-j);if(sc[j]>mx)mx=sc[j];
    }
    float den=expf(sink-mx);for(int j=0;j<n;j++){sc[j]=expf(sc[j]-mx);den+=sc[j];}
    float inv=1.f/den;
    for(int j=0;j<n;j++)accum16(out,&a->v[(first+j)&(VT-1)],sc[j]*inv*gain);
}
static void v_step(const VCore *a,VStream *s,uint8_t tok,float z[VVOC]){
    const VLayout *m=&a->model.m;const float *p=a->p;
    assert(s->pos<16777216ULL);
    int t=(int)s->pos;int rd=ortho_mode_r(a->model.flags);
    s->seen[t&(VT-1)]=tok;s->history=push8(s->history,tok);
    if(t&&s->ridge){
        s->ridge->labels[(t-1)&15]=tok;
        if(!(t&15))commit16(a,s->ridge);
    }
    float xr[VD],xi[VD],r[VD],i[VD],cs[VDH],sn[VDH];
    for(int j=0;j<VDH;j++){cs[j]=cosf(a->omega[j]*t);sn[j]=-sinf(a->omega[j]*t);}
    for(int d=0;d<VD;d++){xr[d]=p[m->emb_r+d*VVOC+tok];xi[d]=p[m->emb_i+d*VVOC+tok];}
    for(int l=0;l<VNL;l++){
        const typeof(m->L[0]) *u=&m->L[l];
        float qr[VD],qi[VD],kr[VD],ki[VD],vr[VD],vi[VD],ar[VD],ai[VD];
        stream_norm(xr,xi,p+u->n1,r,i,VD);
        stream_linear(p+u->wqr,p+u->wqi,r,i,qr,qi,VD,VD);
        stream_linear(p+u->wkr,p+u->wki,r,i,kr,ki,VD,VD);
        stream_linear(p+u->wvr,p+u->wvi,r,i,vr,vi,VD,VD);
        for(int h=0;h<VH;h++){
            int b=h*VDH;C16 key,q,v,tk,tq,y;
            unit16(qr+b,qi+b,&q);unit16(kr+b,ki+b,&key);unit16(vr+b,vi+b,&v);
            float ctrl=p[u->ctrl_b+h];
            for(int j=0;j<VD;j++)ctrl+=p[u->ctrl_wr+h*VD+j]*r[j]+p[u->ctrl_wi+h*VD+j]*i[j];
            int off=h*VR_MAX*VDH;
            lin_fwd(p+u->pkr+off,p+u->pki+off,key.r,key.i,tk.r,tk.i,rd,VDH);
            lin_fwd(p+u->pqr+off,p+u->pqi+off,q.r,q.i,tq.r,tq.i,rd,VDH);
            Dynamics8 *dyn=&s->dyn[l][h];
            delta_step(dyn,rd,a->rot[l][h],&tk,&tq,&v,sigmoidf(ctrl),p[u->ortho_g+h],&y);
            poles8(dyn,a->pole[l][h],p+u->ema_w+h*VEMA,&v,&y);
            if(h<VH/2)convolve16(&s->conv[l][h],t,p+u->loc_cw+h*VCONV,&v,&y);
            else{
                C16 rq,rk;rotate16(&q,cs,sn,&rq);rotate16(&key,cs,sn,&rk);
                attention8(&s->local[l][h-VH/2],t,&rq,&rk,&v,a->gamma[l][h],a->beta[l][h],
                           p[u->loc_sink+h],p[u->loc_gain+h],&y);
            }
            stream_norm(y.r,y.i,p+u->hn+b,ar+b,ai+b,VDH);
        }
        stream_linear(p+u->wor,p+u->woi,ar,ai,r,i,VD,VD);
        for(int d=0;d<VD;d++){xr[d]+=r[d];xi[d]+=i[d];}
        stream_norm(xr,xi,p+u->n2,r,i,VD);
        float gr[VF],gi[VF],br[VF],bi[VF];
        stream_linear(p+u->w1r,p+u->w1i,r,i,gr,gi,VF,VD);
        stream_linear(p+u->w2r,p+u->w2i,r,i,br,bi,VF,VD);
        for(int j=0;j<VF;j++){gr[j]=gr[j]*sigmoidf(gr[j])*br[j];gi[j]=gi[j]*sigmoidf(gi[j])*bi[j];}
        stream_linear(p+u->w3r,p+u->w3i,gr,gi,r,i,VD,VF);
        for(int d=0;d<VD;d++){xr[d]+=r[d];xi[d]+=i[d];}
    }
    stream_norm(xr,xi,p+m->norm_f,r,i,VD);
    memcpy(xr,r,sizeof r);memcpy(xi,i,sizeof i);
    if(s->ridge)for(int h=0;h<VH;h++){
        int b=h*VDH;C16 *k=&s->ridge->pending[h][t&15];unit16(r+b,i+b,k);
        RP yr[VDH],yi[VDH];rmatvec(&s->ridge->A[h],k,yr,yi);
        float scale=p[m->rd_alp+h];
        for(int j=0;j<VDH;j++){xr[b+j]+=scale*(float)yr[j];xi[b+j]+=scale*(float)yi[j];}
    }
    for(int o=0;o<VVOC;o+=16){
        float v[16]={0};
        for(int d=0;d<VD;d++){
            const float *a0=p+m->emb_r+d*VVOC+o,*b0=p+m->emb_i+d*VVOC+o;
            #pragma omp simd
            for(int j=0;j<16;j++)v[j]+=a0[j]*xr[d]+b0[j]*xi[d];
        }
        memcpy(z+o,v,sizeof v);
    }
    if(a->model.flags&FL_BUS_CP){
        int first=t<VT?0:t+1-VT,span=0,best=-1;
        for(int j=t-2;j>=first;j--){
            int n=0;while(n<16&&n<=j-first&&s->seen[(t-n)&(VT-1)]==s->seen[(j-n)&(VT-1)])n++;
            if(n>span){span=n;best=j;if(span==16)break;}
        }
        if(span>=2){
            int bucket=span==2?0:span==3?1:span<=5?2:3;
            float gate=p[m->cp_gb];
            for(int d=0;d<VD;d++)gate+=p[m->cp_gwr+d]*r[d]+p[m->cp_gwi+d]*i[d];
            z[s->seen[(best+1)&(VT-1)]]+=sigmoidf(gate)*p[m->cp_w+bucket]*logf(1.f+(float)span);
        }
    }
    s->pos++;
}

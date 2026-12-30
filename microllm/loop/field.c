#include "field.h"
#include <assert.h>
#include <math.h>
#include <string.h>

void field_reset(PMemory *m) {m->n=0;}
void field_store(PMemory *m,const PState *s,uint8_t y) {
    m->row[m->n%PF_CAP]=(PSaved){s->mid,s->top,y,s->choice[0]};m->n++;
}
static inline int ham(const uint64_t a[2],const uint64_t b[2]) {
    return __builtin_popcountll(a[0]^b[0])+__builtin_popcountll(a[1]^b[1]);
}
static inline unsigned fidelity(const PKey *q,const PKey *k) {
    int re=128-ham(q->r,k->r)-ham(q->i,k->i);
    int im=ham(q->i,k->r)-ham(q->r,k->i);
    return (unsigned)(re*re+im*im);
}
unsigned field_fidelity(const PKey *q,const PKey *k) {return fidelity(q,k);}

static inline void insert(PRow *a,unsigned score,uint8_t y,uint8_t belief) {
    if(score<=a[PF_K-1].fidelity) return;
    unsigned i=PF_K-1;
    while(i && score>a[i-1].fidelity) {a[i]=a[i-1];i--;}
    a[i]=(PRow){(uint16_t)score,y,belief};
}
void field_query(const PMemory *m,const PState *s,PQuery *q) {
    memset(q,0,sizeof *q);
    memcpy(q->choice,s->choice,sizeof q->choice);memcpy(q->lp,s->lp,sizeof q->lp);
    q->entropy=s->entropy;q->collision=s->collision;
    unsigned n=m->n<PF_CAP?m->n:PF_CAP;
    // Stable top K. A more recent observation wins ties. No current
    // label appears in this interface. All rows are trusted prefix data.
    for(unsigned j=1;j<=n;j++) {
        const PSaved *r=&m->row[(m->n-j)%PF_CAP];
        unsigned a=fidelity(&s->mid,&r->mid),b=fidelity(&s->top,&r->top);
        insert(q->nb[0],a,r->y,r->guess);
        insert(q->nb[1],b,r->y,r->guess);
        insert(q->nb[2],(a+b+1)>>1,r->y,r->guess);
    }
}
// Apply the same positive map repeatedly, normalized by the greatest
// fidelity. Each iteration doubles the power, retaining nonnegative mass.
void field_prepare(const PQuery *q,unsigned layers,unsigned style,PRead *v) {
    memset(v,0,sizeof *v);v->q=q;v->layers=layers;v->style=style;
    if(!q) return;
    for(unsigned j=0;j<P_CHOICES;j++) v->prob[j]=expf(q->lp[j]);
    for(unsigned h=0;h<PF_H;h++) {
        const PRow *row=q->nb[h];
        if(!row[0].fidelity) continue;
        for(unsigned j=0;j<PF_K;j++) {
            float r=(float)row[j].fidelity/row[0].fidelity;
            v->w[h][j]=r;
            v->initial[h]+=r;
        }
        for(unsigned k=0;k<layers;k++)
            for(unsigned j=0;j<PF_K;j++) v->w[h][j]*=v->w[h][j];
        for(unsigned j=0;j<PF_K;j++) v->normalizer[h]+=v->w[h][j];
    }
}
static inline int dir(unsigned y,unsigned start,unsigned half) {
    unsigned a=y-start;return a>=2*half?0:a<half?-1:1;
}
void field_features(const PRead *v,unsigned start,unsigned half,float anchor,float x[PF_WIDTH]) {
    const PQuery *q=v->q;
    if(!q) return;
    if(v->style&1) {
        for(unsigned h=0;h<PF_H;h++) {
            const PRow *nb=q->nb[h];
            float *f=x+h*16;
            if(!nb[0].fidelity) continue;
            float actual=0,expected=0,abs_y=0,abs_p=0,total=0,wrong=0,wrong_p=0,hit=0;
            for(unsigned j=0;j<PF_K && nb[j].fidelity;j++) {
                float w=v->w[h][j];
                int y=dir(nb[j].label,start,half),p=dir(nb[j].belief,start,half);
                actual+=w*y;expected+=w*p;
                abs_y+=w*(y!=0);abs_p+=w*(p!=0);
                total+=y;
                if(nb[j].label!=nb[j].belief) {wrong+=w*y;wrong_p+=w*p;}
                if(nb[j].belief==q->choice[0]) hit+=w*y;
            }
            float z=v->normalizer[h],mass=nb[0].fidelity*(1.f/16384);
            float u=actual/z,r=expected/z,delta=u-r;
            f[0]=u;f[1]=r;f[2]=delta*.5f;
            f[3]=actual/(abs_y+.5f);f[4]=expected/(abs_p+.5f);
            f[5]=total/PF_K;
            f[6]=.5f*dir(nb[0].label,start,half);
            f[7]=u*mass;f[8]=delta*mass*.5f;
            f[9]=wrong/z;f[10]=wrong_p/z;f[11]=hit/z;
            f[12]=u/z;f[13]=anchor*mass*.5f;
            f[14]=anchor*(abs_y/z)*.5f;f[15]=u*(v->initial[h]/PF_K);
        }
    }
    if(v->style&2) {
        float m=0,n=0;
        for(unsigned j=0;j<P_CHOICES;j++) {
            int sign=dir(q->choice[j],start,half);
            m+=sign*v->prob[j];n+=(sign!=0)*v->prob[j];
        }
        x[48]=dir(q->choice[0],start,half);
        x[49]=dir(q->choice[1],start,half)*.5f;
        x[50]=m;x[51]=m/(n+.01f);
        x[52]=q->collision*anchor;x[53]=q->entropy*.25f*anchor;
        x[54]=v->prob[0]*x[48];x[55]=v->prob[1]*x[49];
        x[56]=n*anchor;x[57]=x[48]*q->entropy*.25f;
        x[58]=q->collision;x[59]=q->entropy*.2f;
        x[60]=m*anchor*anchor*.25f;x[61]=m*(m*anchor<0);
        x[62]=x[48]*(x[48]*anchor<0);x[63]=x[51]*(n<.1f);
    }
}

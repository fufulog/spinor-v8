#include "mix.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void loop_init(LReadout *net,unsigned mask,unsigned steps,unsigned rounds,float fixed) {
    memset(net,0,sizeof *net);
    net->mask=mask;net->steps=steps;net->rounds=rounds;net->fixed=fixed;
}
static double sig(double a) {return 1./(1.+exp(-a));}
static double loss_bit(double z,int y) {double d=y?-z:z;return fmax(0.,d)+log1p(exp(-fabs(d)));}
static float inv_score(unsigned n) {
    // All scores differ by an integer number of bits.
    uint32_t b=(127-n)<<23; float f;memcpy(&f,&b,4);return f;
}
// The attention score is the number of successful comparisons times
// ln(2). The next-byte histogram at each score is an exact sufficient
// statistic. No softmax is ever taken over the observed next label.
double loop_node(const LReadout *net,const LQuery *q,const PRead *field,unsigned node,unsigned k,double base,LInput *p) {
    unsigned half=128u>>k,start=(node<<(8-k))-256;
    unsigned width=net->mask>L_COMPLETE?L_WIDTH:L_TEXT;
    float *x=p->x;memset(x,0,width*sizeof(float));
    unsigned nh=0;
    float anchor=(float)fmax(-2.,fmin(2.,base*.25));
    float pooled=0;
    for(unsigned j=0;j<L_H;j++) {
        if(!(net->mask&(1u<<j))) continue;
        const LHead *h=q->h+j;
        unsigned best=0,runner=0;
        int sum=0,votes=0,strong=0,n=0,top=0;
        float z=0,sd=0;
        for(unsigned i=0;i<h->n;i++) {
            unsigned d=h->depth[i];
            unsigned u=h->y[i]-start;
            int dir=u>=2*half?0:u<half?-1:1;
            if(d>best) {
                float factor=inv_score(d-best);
                sd*=factor;z*=factor;
                runner=best;best=d;
                strong=top=0;
            } else if(d>runner) runner=d;
            float w=inv_score(best-d);
            z+=w;
            sd+=w*dir;
            n+=dir!=0;sum+=dir;
            if(d==best) {strong+=dir;top+=dir!=0;}
            if(!votes && dir) votes=dir;
        }
        if(!best) continue;
        float *a=x+j*7;
        float vote=sd/(z+.125f);
        float v=strong/(top+.5f);
        a[0]=vote;
        a[1]=sum/(n+1.f);
        a[2]=v;
        a[3]=v*(best>=runner+3);
        a[4]=vote*fminf(1.5f,best*.125f);
        a[5]=.5f*votes;
        a[6]=.5f*anchor*(top>0);
        pooled+=vote;nh+=n>0;
    }
    if(net->fixed!=0) return net->fixed*pooled;
    x[84]=1;x[85]=anchor;
    x[86]=fabsf(anchor);
    x[87]=k*.125f;
    x[88]=nh*(1.f/L_H);
    x[89]=x[88]*anchor;
    x[90]=pooled*(1.f/L_H);
    x[91]=x[90]*(pooled*base<0);
    x[92]=.5f*(q->mode>0); x[93]=.5f*q->layout;
    x[94]=q->mode*(1.f/16);x[95]=fminf(1.f,q->part*(1.f/96));
    if(net->mask>L_COMPLETE) field_features(field,start,half,anchor,x+L_TEXT);
    unsigned mode=q->layout?0:q->mode==0?1:q->mode==1?2:q->mode<=3?3:4;
    p->id[0]=0;
    p->id[1]=1+node;
    p->id[2]=257+q->last;
    p->id[3]=513+k+8*(mode+5*((q->shape==2)+2*(q->shape==3)+3*(q->kind=='(')));
    unsigned bin=(unsigned)(anchor*3.5f+7.5f);
    p->id[4]=769+bin+16*((nh>=4)+(nh>=8)+(nh>=11)+4*(k>>1));
    float v=0;
    const float *a=net->w[p->id[0]],*b=net->w[p->id[1]],*c=net->w[p->id[2]],
                *d=net->w[p->id[3]],*e=net->w[p->id[4]];
    for(unsigned i=0;i<width;i++) v+=x[i]*(a[i]+b[i]+c[i]+d[i]+e[i]);
    return v;
}
LScore loop_score(LReadout *net,const LQuery *q,const PQuery *hidden,const float base[8],uint8_t y,float rate) {
    return loop_path(net,q,hidden,base,y,rate,NULL);
}
LScore loop_path(LReadout *net,const LQuery *q,const PQuery *hidden,const float base[8],uint8_t y,float rate,float out[8]) {
    LScore score={0};LInput p[8];
    unsigned width=net->mask>L_COMPLETE?L_WIDTH:L_TEXT;
    PRead v;
    if(net->mask>L_COMPLETE) {
        assert(hidden);
        field_prepare(hidden,net->rounds,net->mask>>L_H,&v);
    }
    unsigned node=1;
    for(unsigned k=0;k<8;k++) {
        double z=base[k]+loop_node(net,q,&v,node,k,base[k],p+k);
        if(out) out[k]=(float)z;
        int bit=(y>>(7-k))&1;
        p[k].error=(float)(bit-sig(z));
        score.before+=loss_bit(base[k],bit);
        score.after+=loss_bit(z,bit);
        node=node*2+bit;
    }
    if(rate>0 && !net->fixed) for(unsigned k=0;k<8;k++)
        for(unsigned j=0;j<L_SELECT;j++) {
            float eta=p[k].error*rate*(j?1.f:.5f);
            float *row=net->w[p[k].id[j]];
            for(unsigned t=0;t<width;t++) row[t]+=eta*p[k].x[t];
        }
    return score;
}
void loop_predict(const LReadout *net,const LQuery *q,const PQuery *hidden,const double base[256],double out[256]) {
    double tree[512],p[512];LInput t;
    PRead v;
    if(net->mask>L_COMPLETE) {
        assert(hidden);
        field_prepare(hidden,net->rounds,net->mask>>L_H,&v);
    }
    for(unsigned j=0;j<256;j++) tree[256+j]=fmax(base[j],1.e-280);
    for(int i=255;i;i--) tree[i]=tree[2*i]+tree[2*i+1];
    p[1]=1.;
    for(unsigned k=0;k<8;k++) for(unsigned node=1u<<k;node<2u<<k;node++) {
        double z=(float)log(tree[2*node+1]/tree[2*node]);
        z+=loop_node(net,q,&v,node,k,z,&t);
        p[2*node]=p[node]*sig(-z);p[2*node+1]=p[node]*sig(z);
    }
    memcpy(out,p+256,256*sizeof(double));
}
static uint32_t checksum(const LReadout *w) {
    uint32_t h=2166136261u;const uint8_t *s=(const uint8_t*)w;
    for(size_t j=0;j<sizeof *w;j++) h=(h^s[j])*16777619u;
    return h;
}
static int valid(const LReadout *w) {
    if(w->mask>L_ALL || w->steps>L_BOUND || w->rounds>8 || !isfinite(w->fixed) || fabsf(w->fixed)>2) return 0;
    if((w->fixed && w->mask>L_COMPLETE) || (w->rounds && !(w->mask&L_PHASE))) return 0;
    for(unsigned a=0;a<L_CONTEXTS;a++) for(unsigned b=0;b<L_WIDTH;b++)
        if(!isfinite(w->w[a][b]) || fabsf(w->w[a][b])>100) return 0;
    return 1;
}
int loop_save(const LReadout *w,const char *file) {
    if(!valid(w)) return -1;
    FILE *f=fopen(file,"wbx");if(!f) return -1;
    uint32_t header[3]={0x31505357u,sizeof *w,checksum(w)};
    int ok=fwrite(header,sizeof header,1,f)==1 && fwrite(w,sizeof *w,1,f)==1;
    if(fclose(f)) ok=0;
    if(!ok) remove(file);
    return ok?0:-1;
}
int loop_load(LReadout *w,const char *file) {
    FILE *f=fopen(file,"rb");if(!f) return -1;
    LReadout *temp=malloc(sizeof *temp);
    uint32_t h[3];
    int ok=temp && fread(h,sizeof h,1,f)==1 && h[0]==0x31505357u && h[1]==sizeof *w &&
        fread(temp,sizeof *temp,1,f)==1 && fgetc(f)==EOF && !ferror(f) &&
        h[2]==checksum(temp) && valid(temp);
    if(ok) *w=*temp;
    free(temp);fclose(f);return ok?0:-1;
}

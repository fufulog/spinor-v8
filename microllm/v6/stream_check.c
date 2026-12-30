#include "shared.h"
#include "../fast/v6_engine.h"
static int argbest(const float *a){
    int b=0;for(int i=1;i<256;i++)if(a[i]>a[b])b=i;return b;
}
static double lnloss(const float *a,int y) {
    double z=0,m=a[argbest(a)];
    for(int j=0;j<256;j++)z+=exp(a[j]-m);
    return (m-a[y]+log(z))/LN2;
}
static double compare6(const char* tag,float *a,float *b,const int *y,int n){
    double m=0,s=0,r=0,x=0,z=0;int pos=0,err=0;
    for(int i=0;i<256*n;i++){
        double d=fabs(a[i]-b[i]);if(!isfinite(d)){fprintf(stderr,"NaN %d\n",i);exit(1);}
        if(d>m){m=d;pos=i;}
        s+=d*d;r+=a[i]*a[i];
    }
    for(int i=0;i<n;i++){
        err+=argbest(a+256*i)!=argbest(b+256*i);
        x+=lnloss(a+256*i,y[i]);z+=lnloss(b+256*i,y[i]);
    }
    printf("%s n=%d max_abs=%.6g at t=%d byte=%d relative=%.7g greedy_mismatches=%d BPB=%.8f vs %.8f diff=%+.8f\n",
           tag,n,m,pos/256,pos%256,sqrt(s/r),err,x/n,z/n,(z-x)/n);
    fflush(stdout);return sqrt(s/r);
}
enum {LEN6=1152};
static float native[LEN6*256],one[LEN6*256],chunk[LEN6*256];
static void get6(float* x,CUdeviceptr p,int n){CU_CHK(G.cuMemcpyDtoH(x,p,n*4));}
static void probes(VEngine *e,Model *m,Workspace *w,int *x,int T) {
    int n=T*VD;
    CU_CHK(G.cuMemcpyHtoD(w->d_idx,x,T*4));model_forward(m,w,1,T,m->cfg.default_K,0,NULL);
    VBuf *b=calloc(1,sizeof *b);VState *s=calloc(1,sizeof *s);
    vreset(e,1);vrun(e,x,T,NULL,NULL);
    vout(e,b,e->b,sizeof *b);vout(e,s,e->s,sizeof *s);
    float *ar=malloc(n*4),*ai=malloc(n*4);
#define CMP(name,r,im,u,k) do { \
    get6(ar,r,k);get6(ai,im,k); double num=0,den=0; \
    for(int i=0;i<k;i++){VC z=(u);num+=pow(z.x-ar[i],2)+pow(z.y-ai[i],2);den+=ar[i]*ar[i]+ai[i]*ai[i];} \
    printf(" %s=%.3g",name,sqrt(num/fmax(den,1e-30))); }while(0)
    CMP("ng_proj",w->ng_proj_r,w->ng_proj_i,b->ngproj[i/VD][i%VD],n);
    for(int l=0;l<m->cfg.n_layers;l++){
        VRec *r=b->rec+l;StepAct *a=w->S+l;
        printf("\nlayer%d",l);
        CMP("n1",a->n1_r,a->n1_i,s->layer[l].conv[0][i/VD][i%VD],n);
        CMP("q",a->qnr,a->qni,((VC){r->qr[i],r->qi[i]}),n);
        CMP("k",a->knr,a->kni,((VC){r->kr[i],r->ki[i]}),n);
        CMP("v",a->vnr,a->vni,((VC){r->vr[i],r->vi[i]}),n);
        CMP("p",a->psi_r,a->psi_i,((VC){r->pr[i],r->pi[i]}),n);
        CMP("n2",a->n2_r,a->n2_i,s->layer[l].conv[1][i/VD][i%VD],n);
    }
    CMP("psi",w->ridge.xr,w->ridge.xi,b->psi[i/VD][i%VD],n);puts("");
#undef CMP
    free(ar);free(ai);free(s);free(b);
}
static void timing(VEngine *e,int n,int steps){
    CUgraphExec g=vgraph(e,n,0);
    int tok[VT]={65};
    vreset(e,e->live);vinput(e,tok,n);
    for(int i=0;i<32;i++)CU_CHK(FC.cuGraphLaunch(g,e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    double start=now_sec();
    for(int i=0;i<steps;i++)CU_CHK(FC.cuGraphLaunch(g,e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));double t=now_sec()-start;
    printf("warm block T=%d %.2f us/call, %.1f B/s\n",n,1e6*t/steps,steps*n/t);fflush(stdout);
}
int main(int argc,char**argv){
    assert(argc>=2);init_driver();
    Model m;from_ckpt(&m,argv[1]);
    VEngine e;vinit(&e,&m);
    Workspace w;ws_init(&w,m.cfg,1,LEN6,m.cfg.default_K);
    ByteData d=open_split("val");
    int x[LEN6+1];for(int i=0;i<=LEN6;i++)x[i]=d.data[i+3000];
    if(e.live)probes(&e,&m,&w,x,VT);
    CU_CHK(G.cuMemcpyHtoD(w.d_idx,x,LEN6*4));
    model_forward(&m,&w,1,LEN6,m.cfg.default_K,0,NULL);
    CU_CHK(G.cuMemcpyDtoH(native,w.logits,sizeof native));
    vreset(&e,e.live);
    for(int i=0;i<LEN6;i+=VT)vrun(&e,x+i,VT,chunk+256*i,NULL);
    double ref=compare6("train-v-T16",native,chunk,x+1,LEN6);
    vreset(&e,e.live);
    for(int i=0;i<LEN6;i++)vrun(&e,x+i,1,one+256*i,NULL);
    double self=compare6("T1-v-T16",one,chunk,x+1,LEN6);
    for(int n=1;n<=16;n*=2)timing(&e,n,n==1?768:128);
    assert(ref<0.02 && self==0);
    // Check every possible accept length with the SAME speculative graph,
    // including rejected memory writes, full KV wrap, and non-4-aligned cuts.
    for(int n=1;n<=16;n++) {
        int at=1040-n/2-1;
        int ids[VT]={x[at]},gold[VT],got[VT];
        vreset(&e,e.live);vprefill(&e,d.data+3000,at,16);
        float g[256];
        for(int j=0;j<n;j++){
            vrun(&e,ids+j,1,g,gold+j);
            if(j+1<n)ids[j+1]=gold[j];
        }
        float after[256*VT],check[256*VT];
        vrun(&e,x+at+n,VT,after,NULL);
        if(n<VT)ids[n]=(gold[n-1]+1)&255;
        vreset(&e,e.live);vprefill(&e,d.data+3000,at,16);
        int used=vspec(&e,ids,16,got);
        assert(used==n && !memcmp(gold,got,4*n));
        vrun(&e,x+at+n,VT,check,NULL);
        if(memcmp(after,check,sizeof check)) {
            compare6("repair",after,check,x+at+n+1,VT);fprintf(stderr,"repair A=%d\n",n);return 2;
        }
    }
    puts("All 16 forced accept lengths agree through 16 subsequent positions.");
    ws_free(&w);model_free(&m);data_close(&d);
}

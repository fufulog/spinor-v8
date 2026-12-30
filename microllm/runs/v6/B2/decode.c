#define _GNU_SOURCE
// Single stream, raw bytes. The reference, queued and speculative methods all
// generate new tokens. Prompt selection is independent of completion quality.
#include "shared.h"
#include "../fast/v6_engine.h"
enum {PROMPT=1024,EMIT=256,MAXDOC=1024, HASH=4096};
typedef struct {uint8_t buf[PROMPT+EMIT];int head[HASH],prev[PROMPT+EMIT],n;} VDrafter;
static unsigned vhash(const uint8_t *p){
    uint32_t u;memcpy(&u,p,4);
    return (u*2654435761u)>>20;
}
static void feed(VDrafter *d,uint8_t x){
    int j=d->n++;d->buf[j]=x;
    if(j>=3){int *h=d->head+vhash(d->buf+j-3);d->prev[j]=*h;*h=j;}
}
static void start_draft(VDrafter *d,const uint8_t *p){
    d->n=0;memset(d->head,-1,sizeof d->head);
    for(int j=0;j<PROMPT;j++)feed(d,p[j]);
}
// Variable order suffix copy. Periodic runs copy the recently matched period,
// including newly proposed bytes. Nothing past the observed prefix is read.
static int propose(VDrafter *d,int *x,int rem,int mode){
    int n=d->n;const uint8_t *p=d->buf;
    int best=0,j=-1,limit=64;
    x[0]=p[n-1];
    for(int k=d->prev[n-1];k>=3 && limit--;k=d->prev[k]){
        int a=0;
        while(a<=k && a<96 && p[k-a]==p[n-1-a])a++;
        if(a>best){best=a;j=k;if(a>=48)break;}
    }
    int t=best>=9?16:best>=6?8:best>=4?4:1;
    if(mode==3)t=best>=6?16:best>=4?4:1;
    if(mode==4)t=best>=12?16:best>=7?8:best>=5?4:1;
    while(t>rem)t/=2;
    for(int i=1;i<t;i++)x[i]=j+i<n?p[j+i]:x[j+i-n+1];
    return t;
}
typedef struct {uint64_t mapped;int *host;} VReply;
static VReply reply_init(void) {
    CUresult (*alloc)(void**,size_t,unsigned)=sym_req(G.h_cuda,"cuMemHostAlloc");
    CUresult (*map)(CUdeviceptr*,void*,unsigned)=sym_req(G.h_cuda,"cuMemHostGetDevicePointer_v2");
    VReply r; CUdeviceptr addr;
    CU_CHK(alloc((void**)&r.host,128,2));CU_CHK(map(&addr,r.host,0));
    r.mapped=addr;return r;
}
static void mirror(VEngine *e,uint64_t addr){
    CU_CHK(G.cuMemcpyHtoD(VB(e,mailbox),&addr,sizeof addr));
}
static double drive(VEngine *e,VReply r,const uint8_t *prompt,uint8_t *out,int mode,int *calls,int *work,int *rep,int *hist) {
    VDrafter drafter;
    *calls=*work=*rep=0;
    int x[VT]={prompt[PROMPT-1]};
    double start=now_sec();
    if(mode<2){
        vinput(e,x,1);
        for(int j=0;j<EMIT;j++){
            venqueue(e,1,0);
            if(mode==0){
                CU_CHK(FC.cuStreamSynchronize(e->stream));
                out[j]=r.host[0];
            }
        }
        if(mode==1) {
            // Last prompt byte is the first input at absolute index 1023.
            vout(e,out,VB(e,generated)+1023,1);
            vout(e,out+1,VB(e,generated),EMIT-1);
        }
        *calls=*work=EMIT;hist[1]+=EMIT;
    }else{
        start_draft(&drafter,prompt);
        for(int j=0;j<EMIT;){
            int t=propose(&drafter,x,EMIT-j,mode);
            if(t>1 || !j)vinput(e,x,t);
            venqueue(e,t,t>1);
            CU_CHK(FC.cuStreamSynchronize(e->stream));
            int n=r.host[VT];assert(n>0 && n<=t);
            if(n<t){venqueue(e,n,2);(*rep)++;}
            for(int k=0;k<n;k++) {
                uint8_t z=r.host[k];out[j++]=z;feed(&drafter,z);
            }
            hist[n]++;(*calls)++;*work+=t;
        }
        CU_CHK(FC.cuStreamSynchronize(e->stream));
    }
    return now_sec()-start;
}
static void warm(VEngine *e,VReply r,int policy,const uint8_t *p,int modes){
    vreset(e,policy);mirror(e,r.mapped);vprefill(e,p,1023,16);
    int tok[VT]={1},out[VT];
    for(int i=1;i<VT;i++)vgraph(e,i,2);
    for(int t=2;t<=VT;t*=2)vspec(e,tok,t,out);
    for(int t=1;t<VT;t++)venqueue(e,t,2);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    for(int i=0;i<modes;i++){
        uint8_t buf[EMIT];int n,w,j,h[VT+1]={0};
        vreset(e,policy);vprefill(e,p,1023,16);drive(e,r,p,buf,i,&n,&w,&j,h);
    }
}
int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"decode CKPT val|test CSV [docs=48] [reps=3] [policy=1] [modes=3]\n");return 1;}
    int docs=argc>4?atoi(argv[4]):48,reps=argc>5?atoi(argv[5]):3;
    int policy=argc>6?atoi(argv[6]):1,modes=argc>7?atoi(argv[7]):3;
    assert(docs>0 && docs<=MAXDOC && reps>0 && modes>=1 && modes<=5);
    init_driver(); Model m;from_ckpt(&m,argv[1]);VEngine e;vinit(&e,&m);
    VReply r=reply_init();
    ByteData d=open_split(argv[2]);
    Window wins[MAXDOC];
    int count=choose_windows(d,PROMPT,1,wins,MAXDOC);assert(count>=docs);
    FILE *f=fopen(argv[3],"wx");if(!f){perror(argv[3]);return 2;}
    fprintf(f,"rep,file,policy,mode,bytes,sec,calls,verified,repairs,mismatch,unique,most,rep4\n");
    warm(&e,r,policy,wins[0].p,modes);
    const char* names[]={"interactive","queued","copy","long","short"};
    uint8_t (*base)[EMIT]=calloc(docs,EMIT);assert(base);
    printf("weights=%zu state=%zu buffers=%zu memory=%zu docs=%d split=%s policy=%d\n",
           sizeof(VWeights),sizeof(VState),sizeof(VBuf),sizeof(VMemory),docs,argv[2],policy);
    for(int rep=0;rep<reps;rep++)for(int k=0;k<modes;k++) {
        int mode=(k+rep)%modes,tot=0,target=0,repairs=0,errs=0,hist[VT+1]={0};
        double tm=0,repeated=0;
        mirror(&e,mode==1?0:r.mapped);
        for(int i=0;i<docs;i++) {
            int index=(int)((long long)i*count/docs);
            Window win=wins[index];
            vreset(&e,policy);vprefill(&e,win.p,PROMPT-1,VT);
            uint8_t got[EMIT];int n,w,j;
            double t=drive(&e,r,win.p,got,mode,&n,&w,&j,hist);
            tm+=t;tot+=n;target+=w;repairs+=j;
            if(!rep && !mode)memcpy(base[i],got,EMIT);
            int err=0,seen[256]={0},distinct=0,most=0,r4=0;
            for(int b=0;b<EMIT;b++){
                err+=base[i][b]!=got[b];
                if(!seen[got[b]]++)distinct++;
                if(seen[got[b]]>most)most=seen[got[b]];
                if(b>=4 && memmem(got,b,got+b-3,4))r4++;
            }
            repeated+=r4;errs+=err;
            fprintf(f,"%d,%d,%d,%s,%d,%.9f,%d,%d,%d,%d,%d,%d,%d\n",rep,win.id,policy,names[mode],EMIT,t,n,w,j,err,distinct,most,r4);
        }
        fflush(f);
        double num=(double)EMIT*docs;
        printf("rep %d %12s %7.1f B/s %6.2f us/B A=%.2f verified/call=%.2f repairs=%d mismatch=%d/%d repeated4=%.1f%%\n",
              rep,names[mode],num/tm,1e6*tm/num,num/tot,(double)target/tot,repairs,errs,(int)num,100*repeated/(docs*(EMIT-4)));
        fflush(stdout);if(errs)return 3;
    }
    free(base);fclose(f);model_free(&m);data_close(&d);
}

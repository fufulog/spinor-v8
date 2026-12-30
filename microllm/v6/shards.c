// Cold transfer on disjoint file spans. Prefix processing and verification are
// outside read latency. Every byte of the evaluation suffix is scored once.
#include "shared.h"
#include "../fast/v6_engine.h"
#include "../fast/v6_shard.h"
enum{PREFIX=2048,NEXT=2048,CAP=1024};
static Window wins[CAP];static Hash6 model;
static int pred6(float* a){int i=0;for(int j=1;j<256;j++)if(a[j]>a[i])i=j;return i;}
static double nll6(float *a,int y,int *hit) {
    int j=pred6(a);
    *hit+=j==y;
    double m=a[j],s=0;for(j=0;j<256;j++)s+=exp(a[j]-m);
    double l=(m-a[y]+log(s))/LN2;
    assert(isfinite(l) && l>=0);return l;
}
typedef struct {double bits,early,late;int hit;} Score6;
static Score6 score6(VEngine *e,const uint8_t *p) {
    Score6 z={0};
    float v[VT*256];int tok[VT];
    for(int j=0;j<NEXT;j+=VT){
        for(int i=0;i<VT;i++)tok[i]=p[j+i];
        vrun(e,tok,VT,v,NULL);
        for(int i=0;i<VT;i++){
            double a=nll6(v+i*256,p[j+i+1],&z.hit);
            z.bits+=a;if(j+i<256)z.early+=a;if(j+i>=NEXT-256)z.late+=a;
        }
    }
    return z;
}
static void swap6(VEngine *e,const char* dir,VDaughter *a,VDaughter *b,const uint8_t *p){
    VDaughter copy;
    if(dir){
        char dst[1024];assert(snprintf(dst,sizeof dst,"%s.srls",dir)<(int)sizeof dst);
        assert(store6(dst,a));assert(load6(dst,&copy,model));
        assert(!memcmp(a,&copy,sizeof copy));
    }else copy=*a;
    copy.payload.A[0][1]^=16;assert(!validate6(&copy,model));copy=*a;
    Hash6 other;memcpy(other,model,32);other[0]^=2;assert(!validate6(&copy,other));
    assert(memcmp(&a->payload,&b->payload,sizeof a->payload));
    install6(e,b,0);
    vprefill(e,p,73,16);
    VState *prior=malloc(sizeof *prior),*after=malloc(sizeof *after);assert(prior&&after);
    vout(e,prior,e->s,sizeof *prior);
    swap_frozen6(e,&copy);
    vout(e,after,e->s,sizeof *after);
    assert(!memcmp(&after->memory[0],&a->payload,sizeof a->payload));
    swap_frozen6(e,b);vout(e,after,e->s,sizeof *after);
    assert(!memcmp(after,prior,sizeof *after));
    free(prior);free(after);
    CUdeviceptr x=gpu_alloc(2*sizeof(VMemory));
    CU_CHK(FC.cuMemcpyHtoDAsync(x,&a->payload,sizeof a->payload,e->stream));
    CU_CHK(FC.cuMemcpyHtoDAsync(x+sizeof(VMemory),&b->payload,sizeof b->payload,e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    const int M=1000;
    double start=now_sec();
    for(int j=0;j<M;j++)CU_CHK(FC.cuMemcpyDtoDAsync(VS_PTR(e,memory),x+(j&1)*sizeof(VMemory),sizeof(VMemory),e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    double t=now_sec()-start;
    double t0=now_sec();
    for(int j=0;j<M;j++)CU_CHK(G.cuMemcpyHtoD(VS_PTR(e,memory),j&1?&b->payload:&a->payload,sizeof(VMemory)));
    CU_CHK(G.cuCtxSynchronize());
    double th=now_sec()-t0;
    printf("Verified model, digest, 65536 B payload, A-B-A after 73 bytes including full-state equality. Swap D2D queued %.2f us, host synchronous %.2f us\n",t*1e6/M,th*1e6/M);
    CU_CHK(G.cuMemFree(x));
}
int main(int argc,char**argv){
    if(argc<4){fprintf(stderr,"shards CHECKPOINT val|test FRESH_CSV [files=64]\n");return 1;}
    int n=argc>4?atoi(argv[4]):64;
    ByteData d=open_split(argv[2]);
    int q=choose_windows(d,PREFIX+NEXT,1,wins,CAP);assert(n>=2 && n<=q);
    filehash6(argv[1],model);
    init_driver();Model m;from_ckpt(&m,argv[1]);VEngine e;vinit(&e,&m);assert(e.live);
    VDaughter* arc=calloc(n,sizeof *arc);assert(arc);
    FILE *f=fopen(argv[3],"wx");if(!f){perror(argv[3]);return 2;}
    fputs("file,source,mode,n,bits,first256,last256,hit\n",f);
    double t0=now_sec();
    for(int i=0;i<n;i++)compile6(&e,wins[i*q/n].p,PREFIX,&arc[i],model);
    printf("Compiled %d shards from first %d known bytes each, %d writes, %.2f s incl initial graph\n",n,PREFIX,arc->header.count,now_sec()-t0);
    swap6(&e,argv[3],&arc[0],&arc[1],wins[0].p+PREFIX);
    double sums[6]={};
    const char *names[]={"mute","live","same","foreign","same_live","foreign_live"};
    for(int i=0;i<n;i++){
        Window a=wins[i*q/n];
        int wrong=(i+(n/2))%n;
        assert(memcmp(arc[i].header.source,arc[wrong].header.source,32));
        for(int k=0;k<6;k++){
            int j=(k&1)?wrong:i;
            if(k<=1)vreset(&e,k);
            else install6(&e,arc+j,k>=4);
            Score6 z=score6(&e,a.p+PREFIX);
            sums[k]+=z.bits;
            fprintf(f,"%d,%d,%s,%d,%.10f,%.10f,%.10f,%d\n",a.id,k<=1?-1:wins[j*q/n].id,names[k],NEXT,z.bits,z.early,z.late,z.hit);
        }
        if(i%8==7)fflush(f);
    }
    if(fclose(f))return 1;
    for(int k=0;k<6;k++)printf("%-14s %.7f BPB\n",names[k],sums[k]/(n*NEXT));
    printf("Total %.2f s\n",now_sec()-t0);free(arc);model_free(&m);data_close(&d);
}

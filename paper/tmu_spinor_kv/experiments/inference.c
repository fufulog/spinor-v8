/* Review harness. Host code needs dynamic CUDA, cuBLAS and NVRTC. Run via scripts/guard.py. */
#define _DEFAULT_SOURCE
#include "v8_shared.h"
#include "review_engine.h"
#include "review_util.h"

#define ROOT "../../../microllm/"
#define MAXCTX 65536
#define T8 8192
static VEngine e;
static CUdeviceptr d_mask;
static uint8_t mask[MAXCTX/4], saved[MAXCTX/4], control[MAXCTX/4];
static float logits[16*256];
static int step=16, mode=0, live=0, masked=0, capacity=0;
static double bpb_clean(const float *p,int tok,int *am){
    double v=bpb_logits(p,tok,am);
    assert(isfinite(v) && v>=-1e-9);
    return v;
}
static void print_memory(const char *stage){
    typedef CUresult (*mem_t)(size_t *, size_t *);
    mem_t fn=(mem_t)dlsym(G.h_cuda,"cuMemGetInfo_v2");
    size_t avail,total;
    assert(fn); CU_CHK(fn(&avail,&total));
    fprintf(stderr,"GPU %s global_used_MiB=%.4f\n",stage,(total-avail)/1048576.);
}
static void setup_model(Model *m,int max_len,int batch,int point) {
    capacity=max_len; review_batch=batch; review_raw=getenv("RAW_KV")!=NULL; if (review_raw) assert(point);
    g_loc_w_override=VW;
    init_driver();
    print_memory("after_init");
    const char *ckpt=getenv("REVIEW_CKPT");
    if (!ckpt) ckpt=ROOT "runs/v8/pretrain_12l_27m/v8_base_8k.bin";
    from_ckpt(m,ckpt);
    m->cfg.loc_w=VW;
#ifdef V8_CTX8K
    g_v8_cu_override="full.cu"; g_v8_ptx_override="full.ptx";
    if(getenv("SIM_HYBRID")){
        g_v8_cu_override="hybrid.cu"; g_v8_ptx_override="hybrid.ptx";
        assert(step==1);
    }
#else
    g_v8_cu_override=batch?"batched.cu":"mip.cu";
    g_v8_ptx_override=batch?"batched.ptx":"mip.ptx";
    if(getenv("REVIEW_SOURCE")){
        g_v8_cu_override=getenv("REVIEW_SOURCE"); g_v8_ptx_override=getenv("REVIEW_PTX");
        assert(g_v8_ptx_override);
    }
#endif
    vinit(&e,m);
    fprintf(stderr,"params=%zu VW=%d nl=%d VState=%zu VWeights=%zu VBuf=%zu VTMUDev=%zu kernel=%s\n",(size_t)m->n_params,VW,e.nl,sizeof(VState),sizeof(VWeights),sizeof(VBuf),sizeof(VTMUDev),g_v8_cu_override);
    print_memory("after_vinit");
#ifndef V8_CTX8K
    if(!getenv("HOT_ONLY")){
        vtmu_enable(&e,max_len,max_len);
        if(!point) vtmu_set_linear_filter(&e,1);
        d_mask=gpu_alloc(max_len/4);
        print_memory("after_vtmu");
        typedef CUresult (*attr_t)(int *,int,CUfunction);
        attr_t fn=(attr_t)dlsym(G.h_cuda,"cuFuncGetAttribute");
        assert(fn);
        const char *kernels[]={"v6_tmu_attn_t1","v6_tmu_attn_q4","review_batch"};
        for(int j=0;j<2+batch;j++){
            int reg,loc;
            CUfunction k=gpu_fn(e.mod,kernels[j]);
            CU_CHK(fn(&reg,4,k)); CU_CHK(fn(&loc,3,k));
            fprintf(stderr,"%s num_regs=%d local_bytes_per_thread=%d\n",kernels[j],reg,loc);
        }
    }
#endif
}
static void start_case(int arm) {
    mode=arm; live=arm==3||arm==4; masked=live||arm==5||arm==6||arm==7||arm==8;
    vreset(&e,1);
    memset(mask,0,sizeof mask);
    if(!e.tmu_on) return;
    int actual=arm>=5 ? 3+((arm-5)%2):arm;
    vtmu_set_mip_mode(&e,actual);
    if(masked) {
        if(!live) memcpy(mask,arm<7?saved:control,capacity/4);
        CU_CHK(G.cuMemcpyHtoD(d_mask,mask,capacity/4));
        CU_CHK(G.cuMemcpyHtoD(VS_PTR(&e,far_dev),&d_mask,sizeof d_mask));
    }
}
/* Each bit is the OR of (next-byte NLL > .5 bits) at positions 4g..4g+3.
   No group can enter cold attention until >1K later. Publishing in chunks is causal. */
static void push_mask(int p,int n) {
    if(!live) return;
    int last=(p+n)/4,first=p/4;
    if(last>first) CU_CHK(G.cuMemcpyHtoD(d_mask+first,mask+first,last-first));
}
static void feed(const uint8_t *x,int p,int n) {
    int in[16]; assert(n>0 && n<=16);
    for(int j=0;j<n;j++) in[j]=x[p+j];
    vrun(&e,in,n,logits,NULL);
}
static int coarse_count(int n) {
    int s=0;
    for(int i=0;i<n/4;i++) s+=!mask[i];
    return s;
}
static void docs(ByteData td,int first,int last,int arms[],int na,int old) {
    FILE *f=fopen("../data/windows.tsv","r"); assert(f);
    puts("doc,record,offset,mode,step,bpb_all,bpb_early,bpb_tail,hits_all,hits_tail,coarse_eligible,eligible,seconds,trace");
    for(int i=0;i<last;i++) {
        int id,off,sz;
        assert(fscanf(f,"%d%d%d",&id,&off,&sz)==3);
        if(i<first) continue;
        if(old){
            id=-1; off=i*((td.len-T8)/(old-1)); if(off+T8>=td.len) off=(int)td.len-T8-1;
        }
        assert(off>=0 && (size_t)off+T8<td.len);
        const uint8_t *x=td.data+off;
        for(int ai=0;ai<na;ai++) {
            int arm=arms[ai]; start_case(arm);
            double sum=0,tail=0,early=0;
            int hits=0,thits=0;
            uint64_t digest=14695981039346656037ULL;
            double t0=now_sec();
            for(int p=0;p<T8;p+=step){
                feed(x,p,step);
                for(int j=0;j<step;j++){
                    int a=p+j,tgt=x[a+1],am;
                    double loss=bpb_clean(logits+j*256,tgt,&am);
                    if(live || arm==0) mask[a/4]|=loss>.5;
                    sum+=loss; hits+=am==tgt;
                    if(a>=4096){tail+=loss; thits+=am==tgt;}
                    if(a<1024) early+=loss;
                }
                const uint8_t *bits=(const uint8_t *)logits;
                for(size_t b=0;b<(size_t)step*256*sizeof(float);b++) digest=(digest^bits[b])*1099511628211ULL;
                push_mask(p,step);
            }
            if(arm==0){
                memcpy(saved,mask,sizeof mask); memcpy(control,mask,sizeof mask);
                /* Offline shuffled mask, same number of eligible coarse quads. */
                unsigned rng=85404u+i;
                for(int k=(T8-1024)/4-1;k>0;k--){
                    rng=rng*1664525u+1013904223u;
                    int u=(int)(((uint64_t)rng*(k+1))>>32);
                    uint8_t z=control[u]; control[u]=control[k]; control[k]=z;
                }
            }
            int count=masked?coarse_count(T8-1024):(arm==1||arm==2?(T8-1024)/4:0);
            printf("%d,%d,%d,%d,%d,%.10f,%.10f,%.10f,%d,%d,%d,%d,%.4f,%016llx\n",i,id,off,arm,step,sum/T8,early/1024,tail/4096,hits,thits,count,(T8-1024)/4,now_sec()-t0,(unsigned long long)digest);
        }
    }
    assert(fclose(f)==0);
}
static void hexprint(const uint8_t *b,int n) {
    for(int i=0;i<n;i++) printf("%02x",b[i]);
}
static void probes(int first,int last,int arms[],int na) {
    int use_jobs=getenv("LIVE_JOBS")!=NULL;
    ByteData bd=data_open(use_jobs?"live_jobs.bin":"episodes.bin");
    PrimIndex pi=prim_index_build(&bd);
    assert(pi.n_eps==(use_jobs?18:48) && last<=(int)pi.n_eps);
    CUdeviceptr snapshot=gpu_alloc(sizeof(VState));
    puts("id,mode,body_bytes,bpb,hits,coarse_header,teacher_top1_hex,free_hex");
    for(int i=first;i<last;i++) {
        PrimEp ep=pi.eps[i];
        int s=(int)ep.split, n=(int)(ep.len-ep.split);
        assert(n>0 && n<128 && ep.len<8192);
        const uint8_t *x=bd.data+ep.off;
        for(int ai=0;ai<na;ai++){
            int arm=arms[ai];
            start_case(arm);
            for(int p=0;p<s-1;p+=step) {
                int k=s-1-p; if(k>step) k=step;
                feed(x,p,k);
                if(live||arm==0) for(int j=0;j<k;j++){
                    double val=bpb_clean(logits+j*256,x[p+j+1],NULL);
                    mask[(p+j)/4]|=val>.5;
                }
                push_mask(p,k);
            }
            if(arm==0) memcpy(saved,mask,sizeof mask);
            /* Suffix is shorter than VW, so the cold region is unchanged on replay. */
            CU_CHK(FC.cuMemcpyDtoDAsync(snapshot,e.s,sizeof(VState),e.stream));
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            int pos=e.tmu_pos,committed=e.tmu_committed;
            uint8_t pred[128],gen[128];
            double sum=0;
            int hits=0;
            for(int j=0;j<n;j++){
                feed(x,s-1+j,1); int am;
                sum+=bpb_clean(logits,x[s+j],&am); pred[j]=am;
                hits+=am==x[s+j];
            }
            CU_CHK(FC.cuMemcpyDtoDAsync(e.s,snapshot,sizeof(VState),e.stream));
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            e.tmu_pos=pos; e.tmu_committed=committed;
            int in=x[s-1];
            for(int j=0;j<n;j++){
                vrun(&e,&in,1,logits,NULL);
                int am;
                (void)bpb_clean(logits,x[s+j],&am); gen[j]=am; in=am;
            }
            assert(gen[0]==pred[0]);
            printf("%d,%d,%d,%.10f,%d,%d,",i,arm,n,sum/n,hits,masked?coarse_count(160):0);
            hexprint(pred,n); putchar(','); hexprint(gen,n); putchar('\n');
        }
    }
    G.cuMemFree(snapshot); free(pi.eps); data_close(&bd);
}
#include "padded.h"
static void speed(ByteData td,int reps,int arms[],int na){
    int start=capacity-256;
    assert(na>0 && (size_t)capacity<td.len);
    if(e.tmu_on) start_case(0); else start_case(-1);
    feed(td.data,0,1); feed(td.data,1,16);
    start_case(e.tmu_on?0:-1);
    double t0=now_sec();
    for(int p=0;p<start;p+=16){
        feed(td.data,p,16);
        if(e.tmu_on) for(int j=0;j<16;j++) mask[(p+j)/4]|=bpb_clean(logits+j*256,td.data[p+j+1],NULL)>.5;
    }
    int el=(start-1024)/4;
    fprintf(stderr,"prefill=%d sec=%.6f coarse_count=%d eligible=%d\n",start,now_sec()-t0,coarse_count(start-1024),el);
    if(e.tmu_on) CU_CHK(G.cuMemcpyHtoD(d_mask,mask,capacity/4));
    CUdeviceptr snap=gpu_alloc(sizeof(VState));
    CU_CHK(FC.cuMemcpyDtoDAsync(snap,e.s,sizeof(VState),e.stream));
    CU_CHK(FC.cuStreamSynchronize(e.stream));
    puts("context,round,order,mode,tokens,seconds,bytes_s");
    for(int round=0;round<reps;round++){
        for(int j=0;j<na;j++){
            int arm=arms[(round+j)%na];
            CU_CHK(FC.cuMemcpyDtoDAsync(e.s,snap,sizeof(VState),e.stream));
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            if(e.tmu_on){
                vtmu_sync_pos(&e,start); vtmu_set_mip_mode(&e,arm);
                if(arm>=3) CU_CHK(G.cuMemcpyHtoD(VS_PTR(&e,far_dev),&d_mask,sizeof d_mask));
            }
            feed(td.data,start,1);
            int flag=0;
            if(arm>=3) flag=(bpb_clean(logits,td.data[start+1],NULL)>.5);
            double ts=now_sec();
            for(int p=start+1;p<capacity;p++){
                feed(td.data,p,1);
                if(arm>=3){
                    flag|=bpb_clean(logits,td.data[p+1],NULL)>.5;
                    if((p&3)==3) {
                        uint8_t bit=flag;
                        CU_CHK(G.cuMemcpyHtoD(d_mask+p/4,&bit,1));
                        flag=0;
                    }
                }
            }
            double dt=now_sec()-ts;
            printf("%d,%d,%d,%d,255,%.8f,%.6f\n",capacity,round,j,arm,dt,255/dt);
        }
    }
    G.cuMemFree(snap);
}
int main(int argc,char **argv){
    /* ACTION FIRST LAST STEP ARM... . For speed FIRST=capacity LAST=repeats. */
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc<6||argc>16) return 2;
    int first=atoi(argv[2]),last=atoi(argv[3]); step=atoi(argv[4]);
    int arms[12],na=argc-5; assert(step==1||step==16);
    for(int i=0;i<na;i++){arms[i]=atoi(argv[5+i]);assert(arms[i]>=-2 && arms[i]<=8);}
    int sp=!strcmp(argv[1],"speed");
    Model m;
    setup_model(&m,sp?first:T8,!sp && step>1 && !getenv("STOCK_Q4"),getenv("POINT")!=NULL);
    ByteData td=data_open(ROOT "data/blood_test.bin");
    if(!strcmp(argv[1],"doc") || !strcmp(argv[1],"legacy")){
        assert(first>=0&&last<=16&&last>first);
        docs(td,first,last,arms,na,!strcmp(argv[1],"legacy")?last:0);
    } else if(!strcmp(argv[1],"probe")) probes(first,last,arms,na);
    else if(!strcmp(argv[1],"padded")) padded(arms,na);
    else if(sp) speed(td,last,arms,na);
    else return 2;
    print_memory("end");
    if(d_mask) G.cuMemFree(d_mask);
    vtmu_free(&e); data_close(&td); model_free(&m);
    return 0;
}

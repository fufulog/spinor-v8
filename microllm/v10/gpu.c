// FP16 CUDA graph runner. All output and final state checks are outside the
// decode clock. The final stream fence is INSIDE, even for asynchronous work.
#include "ridge_reference.h"
#include "resident_gpu.h"
#include <errno.h>

typedef struct {
    int emitted,blocks,spec,singles,accepted,partial,repeat,distinct;
    double seconds,verify,post,single;
    uint64_t trace;
    uint8_t bytes[EMIT10];
} Gen10;
static uint64_t digest10(uint64_t x,const void *data,size_t n){
    const uint8_t *p=data;
    for(size_t i=0;i<n;i++)x=(x^p[i])*UINT64_C(1099511628211);
    return x;
}
static const uint64_t basis10=UINT64_C(14695981039346656037);

// Exact byte image of the continuation state. No scratch, pointer values,
// stale planar mirrors of packed KV or unused padded storage.
typedef struct {uint8_t *p;size_t n,cap;} Image10;
static void append10(Image10 *im,CUdeviceptr src,size_t n){
    if(im->n+n>im->cap){
        im->cap=2*(im->n+n);
        im->p=realloc(im->p,im->cap);assert(im->p);
    }
    CU_CHK(G.cuMemcpyDtoH(im->p+im->n,src,n));im->n+=n;
}
static void picture10(GPU10 *a,Image10 *im){
    im->n=0;
    FastEngine *e=&a->eng;
    int D=e->cfg.dim,H=e->cfg.n_heads;
    append10(im,e->d_pos,4);
    int pos;memcpy(&pos,im->p,4);assert(pos==a->state.pos);
    for(int i=0;i<e->cfg.n_layers;i++){
        StreamLayerState *s=&a->state.L[i];
        append10(im,s->conv_r,8*D*4);append10(im,s->conv_i,8*D*4);
        append10(im,s->ortho_mr,H*1024*4);append10(im,s->ortho_mi,H*1024*4);
        append10(im,s->ema_rr,H*EMA_M*DH32*4);append10(im,s->ema_ri,H*EMA_M*DH32*4);
        append10(im,s->holo_state,H*128*4);
        append10(im,e->C[i].loc_kv,(size_t)H*STREAM_LOC_W*DH32*(e->kv_fp16?8:16));
    }
    append10(im,a->rg.G,H*1024*4);append10(im,a->rg.B,H*1024*4);
}
static void compare10(const Image10 *a,const Image10 *b,const char *where,int doc){
    assert(a->n==b->n);
    if(memcmp(a->p,b->p,a->n)){
        size_t i=0;while(i<a->n&&a->p[i]==b->p[i])i++;
        fprintf(stderr,"%s differs in doc %d at %zu/%zu, bytes %d %d\n",where,doc,i,a->n,a->p[i],b->p[i]);
        abort();
    }
}
static void suffix10(GPU10 *a,const uint8_t *doc){
    lsi_reset(&a->draft);
    for(int i=0;i<PREFILL10;i++){
        a->prefix[i]=doc[i];lsi_push(&a->draft,doc[i]);
    }
}
// A previously compiled, independent resident shard. Same prefill as part 4
// of ridge_gpu_bench. Loading happens after prefill, outside generation.
static void bind_gpu10(GPU10 *a,const uint8_t *doc,const GpuRidgeShard *shard){
    suffix10(a,doc);
    stream_state_reset(&a->state);fast_sync_state_in(&a->eng,&a->state);
    for(int i=0;i<PREFILL10-1;i+=CHUNK10){
        int n=PREFILL10-1-i<CHUNK10?PREFILL10-1-i:CHUNK10;
        tc_forward_chunk(&a->tv,&a->state,a->prefix+i,n,NULL,0);
    }
    ridge_gpu_load_shard(&a->rg,shard);
    CU_CHK(FC.cuStreamSynchronize(a->eng.stream));
}
// Cold prompt-derived shard only. The compile pass already populated the
// causal parent state. Preserve it and remove the duplicate prefill.
static void compile_gpu10(GPU10 *a,const uint8_t *doc,GpuRidgeShard *out){
    suffix10(a,doc);
    FastEngine *e=&a->eng;
    RidgeGpuEngine *r=&a->rg;
    stream_state_reset(&a->state);fast_sync_state_in(e,&a->state);
    ridge_gpu_zero(r);
    ridge_gpu_set_params(r,30.f,4.f,1.f,1.f,4,0,0);
    for(int i=0;i<PREFILL10-1;i+=CHUNK10){
        int tail= i+CHUNK10>=PREFILL10;
        int n=CHUNK10-tail;
        CU_CHK(FC.cuMemcpyHtoDAsync(e->c_tok,a->prefix+i,n*sizeof(int),e->stream));
        CU_CHK(FC.cuMemcpyHtoDAsync(r->c_targets,a->labels+i,n*sizeof(int),e->stream));
        CU_CHK(FC.cuGraphLaunch(a->compile[tail],e->stream));
        a->state.pos+=n;
    }
    if(out)ridge_gpu_save_shard(r,out);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    ridge_gpu_set_params(r,30.f,4.f,1.f,1.f,4,1,1);
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}
static inline int width10(LocalSuffixIdx *l,int limit,int rem,int streak,int *draft){
    int conflict=0,m=lsi_propose(l,draft+1,limit-1,&conflict);
    if(limit>=32&&streak&&m>=12&&rem>=32)return 32;
    if(m>=8&&rem>=16)return 16;
    return rem>=8&&(m>=5||(m>=4&&!conflict))?8:1;
}
// Per-block audit can additionally check every logit and the rollback
// trajectory, including the predictions beyond a mismatch.
static void audit_block10(GPU10 *a,Image10 *im,int B,int A,const int *winner){
    size_t at=im->n;
    append10(im,B==1?a->eng.logits:a->eng.c_logits,(size_t)B*256*sizeof(float));
    for(int j=0;j<B;j++){
        float *p=(float *)(im->p+at)+256*j;
        for(int i=0;i<256;i++)assert(isfinite(p[i]));
        if(j<A)assert(argmax256(p)==winner[j]);
    }
    append10(im,a->rg.G,(size_t)a->rg.H*4096);
    append10(im,a->rg.B,(size_t)a->rg.H*4096);
}

static Gen10 decode_gpu10(GPU10 *a,int online,int fast,int scalar,int n,int profile,Image10 *audit){
    FastEngine *e=&a->eng;
    StreamState *st=&a->state;
    RidgeGpuEngine *r=&a->rg;
    CUstream s=e->stream;
    int cur=a->prefix[PREFILL10-1],streak=0;
    float scores[256*MAXB10];
    int local[MAXB10],chosen[MAXB10];
    Gen10 g={.trace=basis10};
    assert(st->pos==PREFILL10-1&&n>0&&n<=EMIT10);
    if(audit)audit->n=0;
    double start=now_sec();
    while(g.emitted<n){
        int *draft=fast?a->in:local;
        int *winner=fast?a->out:chosen;
        draft[0]=cur;
        int B=scalar?1:width10(&a->draft,a->limit,n-g.emitted,streak,draft);
        int A=1;
        double t=profile?now_sec():0;
        if(fast){
            CUgraphExec graph=B==1?a->single[online]:a->chunk[pow2_idx(B)];
            CU_CHK(FC.cuGraphLaunch(graph,s));
            CU_CHK(FC.cuStreamSynchronize(s));
        }else if(B==1){
            ridge_gpu_step_t1(r,st,cur,scores,NULL);
            winner[0]=argmax256(scores);
        }else{
            ridge_gpu_tc_chunk(r,st,draft,B,scores,1,0);
            winner[0]=argmax256(scores);
        }
        while(A<B&&winner[A-1]==draft[A]){
            if(!fast)winner[A]=argmax256(scores+256*A);
            A++;
        }
        if(profile){
            double now=now_sec();
            if(B>1)g.verify+=now-t;else g.single+=now-t;
            t=now;
        }
        if(B==1){
            if(fast)st->pos++;
            else if(online)ridge_gpu_update_t1_after(r,st,winner[0]);
            g.singles++;
        }else{
            if(fast){
                // Winners 0..A-2 equal draft 1..A-1. Winner A-1 is the
                // correction. No target upload, label guess or rejected write.
                CU_CHK(FC.cuGraphLaunch(a->post[online][A<B][A],s));
                st->pos+=A;
            }else{
                fast_commit_speculative(e,st,A,B);
                if(online)ridge_gpu_commit_chunk(r,winner,A,0);
            }
            g.spec++;g.accepted+=A;g.partial+=(A<B);
        }
        if(profile)g.post+=now_sec()-t;
        if(audit){
            CU_CHK(FC.cuStreamSynchronize(s));audit_block10(a,audit,B,A,winner);
        }
        streak=B>1&&A==B?streak+1:0;
        g.trace=(g.trace^(unsigned)(B*256+A))*UINT64_C(1099511628211);
        g.blocks++;
        for(int j=0;j<A;j++){
            cur=winner[j];assert((unsigned)cur<256);
            g.bytes[g.emitted++]=(uint8_t)cur;
            if(!scalar)lsi_push(&a->draft,(uint8_t)cur);
        }
    }
    CU_CHK(FC.cuStreamSynchronize(s));
    g.seconds=now_sec()-start;
    assert(st->pos==PREFILL10-1+n&&g.emitted==n);
    int run=0,seen[256]={0};
    for(int j=0;j<n;j++){
        g.distinct+=!seen[g.bytes[j]];seen[g.bytes[j]]=1;
        run=j&&g.bytes[j]==g.bytes[j-1]?run+1:1;
        if(run>g.repeat)g.repeat=run;
    }
    return g;
}

static void print_gpu10(FILE *f,const char *id,int doc,int rep,int order,int online,
                        const char *arm,Gen10 g,double setup,const Image10 *im,const Gen10 *scalar){
    int same=0;for(int j=0;j<g.emitted;j++)same+=g.bytes[j]==scalar->bytes[j];
    fprintf(f,"%s,%d,%d,%d,%s,%s,%d,%.9f,%.9f,%d,%d,%d,%d,%d,%d,%d,%d,%016" PRIx64 ",%016" PRIx64 ",%016" PRIx64 ",%.9f,%.9f,%.9f\n",
        id,doc,rep,order,online?"online":"frozen",arm,g.emitted,g.seconds,setup,
        g.blocks,g.singles,g.spec,g.accepted,g.partial,g.repeat,g.distinct,same,
        digest10(basis10,g.bytes,g.emitted),g.trace,digest10(basis10,im->p,im->n),
        g.single,g.verify,g.post);
    fflush(f);
}
static void same_gen10(Gen10 x,Gen10 y){
    assert(x.emitted==y.emitted&&x.blocks==y.blocks&&x.trace==y.trace);
    assert(!memcmp(x.bytes,y.bytes,x.emitted));
}

int gpu_bench(const char *path,int small,int ndoc,int reps,int pilot){
    assert(ndoc>=1&&ndoc<=48&&reps>=1&&reps<=20);
    FILE *f=fopen(path,"wx");if(!f)return errno;
    fputs("model,doc,rep,order,memory,arm,n,seconds,setup,blocks,singles,spec,accepted,partial,longest,distinct,same_as_t1,hash,decisions,state,single,verify,post\n",f);
    size_t bytes;
    uint8_t *data=load_file_bin("data/blood_test.bin",&bytes);
    DocSpan docs[48];assert(find_docs(data,bytes,2049,docs,48)==48);
    GPU10 *a=calloc(1,sizeof *a);assert(a);
    const char *id=small?"S15":"M3";
    double t0=now_sec();
    init10(a,small);
    GpuRidgeShard sh[2]={0};
    for(int i=0;i<2;i++)gpu_ridge_shard_alloc(sh+i,a->rg.H);
    printf("%s init %.4f s, maximum block %d, shard %d bytes\n",id,now_sec()-t0,a->limit,8192*a->rg.H);
    fflush(stdout);
    const uint8_t *warm=data+docs[0].start;
    ridge_gpu_compile_shard(&a->rg,&a->state,warm,PREFILL10,&sh[0]);
    compile_gpu10(a,warm,&sh[1]);
    for(int k=0;k<2;k++)for(int z=0;z<2;z++){
        bind_gpu10(a,warm,&sh[0]);
        decode_gpu10(a,k,z,0,EMIT10,0,NULL);
    }
    Image10 setup[2]={0},final[2]={0},blocks[2]={0};
    long checked=0;
    for(int d=0;d<ndoc;d++){
        const uint8_t *doc=data+docs[d].start;
        Gen10 scalar={0},runs[2][2]={0};
        for(int rep=0;rep<reps;rep++){
            double cold[2];
            for(int order=0;order<2;order++){
                int fast=(order+d+rep)%2;
                double t=now_sec();
                if(fast)compile_gpu10(a,doc,&sh[1]);
                else{
                    ridge_gpu_compile_shard(&a->rg,&a->state,doc,PREFILL10,&sh[0]);
                    bind_gpu10(a,doc,&sh[0]);
                }
                cold[fast]=now_sec()-t;
                picture10(a,&setup[fast]);
            }
            compare10(&setup[0],&setup[1],"after prefix",d);
            if(!rep){
                bind_gpu10(a,doc,&sh[0]);
                scalar=decode_gpu10(a,0,0,1,EMIT10,0,NULL);
                picture10(a,&final[0]);
                print_gpu10(f,id,d,rep,0,0,"t1",scalar,0,&final[0],&scalar);
                if(pilot){
                    bind_gpu10(a,doc,&sh[1]);
                    Gen10 fused=decode_gpu10(a,0,1,1,EMIT10,0,NULL);
                    picture10(a,&final[1]);
                    same_gen10(scalar,fused);compare10(&final[0],&final[1],"T1",d);
                    print_gpu10(f,id,d,rep,1,0,"t1_fused",fused,0,&final[1],&scalar);
                }
            }
            for(int opt=0;opt<2;opt++){
                int online=(d+opt+rep)%2;
                for(int order=0;order<2;order++){
                    int fast=(order+online+d+rep)%2;
                    bind_gpu10(a,doc,&sh[fast]);
                    Gen10 g=decode_gpu10(a,online,fast,0,EMIT10,pilot,NULL);
                    if(rep)same_gen10(g,runs[online][fast]);
                    runs[online][fast]=g;
                    picture10(a,&final[fast]);
                    print_gpu10(f,id,d,rep,order,online,fast?"graph":"legacy",g,cold[fast],&final[fast],&scalar);
                }
                same_gen10(runs[online][0],runs[online][1]);
                compare10(&final[0],&final[1],"after generation",d);
                if(pilot&&!rep){
                    for(int fast=0;fast<2;fast++){
                        bind_gpu10(a,doc,&sh[fast]);
                        Gen10 g=decode_gpu10(a,online,fast,0,EMIT10,0,&blocks[fast]);
                        same_gen10(g,runs[online][fast]);
                    }
                    compare10(&blocks[0],&blocks[1],"logits and memory after each block",d);
                    checked+=runs[online][0].blocks;
                }
            }
        }
    }
    printf("%s %d docs, %d passes, state %zu bytes, exact output and state, %ld audited blocks\n",
           id,ndoc,reps,final[0].n,checked);fflush(stdout);
    for(int i=0;i<2;i++){
        gpu_ridge_shard_free(&sh[i]);
        free(setup[i].p);free(final[i].p);free(blocks[i].p);
    }
    free(data);
    return fclose(f)?EIO:0;
}

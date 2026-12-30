// M3 only. Use the archived sampler, GPU setup and written weights unchanged.
#include "live_base.h"
#include "parallel.h"
#include "decode.h"
#include <assert.h>
enum { PARENT_ONLY, WRITTEN_ONLY, JOINT, DENSE, AUDIT, NT=512, NCONT=64 };
typedef struct {
    Live *l;
    Written prior;
    LReadout loop;
    LProgram p;
    LMemory tape,working;
    PMemory memory;
    WMemory base,wm;
    CState cs;
    PState start;
    float r[NT*256],i[NT*256],u[NT*256],v[NT*256],z[NT*256];
} Runner;
typedef struct {double elapsed,head,step,recall;unsigned decisions,nodes;} Timing;
static void capture_phase(Runner *r,int n) {
    Workspace *w=&r->l->workspace;
    StepAct *s=w->S+r->l->model.cfg.n_layers/2;
    size_t bytes=(size_t)n*256*sizeof(float);
    CU_CHK(G.cuMemcpyDtoH(r->r,s->n1_r,bytes));
    CU_CHK(G.cuMemcpyDtoH(r->i,s->n1_i,bytes));
    CU_CHK(G.cuMemcpyDtoH(r->u,w->fn_r,bytes));
    CU_CHK(G.cuMemcpyDtoH(r->v,w->fn_i,bytes));
}
static void encode_at(Runner *r,PState *q,int j) {
    int k=j*256;
    phase_encode(q,256,r->r+k,r->i+k,r->u+k,r->v+k,r->z+k);
}
static void setup(Runner *r,const uint8_t *input,size_t old,size_t n) {
    if(!n || n>INT32_MAX || old>INT32_MAX-n) fail_live("bad prompt size");
    Live *l=r->l;
    restore(&l->context,n+old);
    daughter_prime(&l->context,input,old+1);
    l->net=l->initial;
    stream_state_reset(&l->prompt);
    field_reset(&r->memory);
    loop_reset(&r->tape);
    loop_prime(&r->tape,input,old+n);
    written_reset(&r->base);
    written_prime(&r->prior.w,&r->base,input,old+n);
    corpus_reset(&r->prior.corpus,&r->cs);
    corpus_prime(&r->prior.corpus,&r->cs,input,old+n);
    for(size_t off=0;off<n;) {
        int tokens[NT],count=(n-off>NT)?NT:(int)(n-off);
        for(int j=0;j<count;j++) tokens[j]=input[old+off+j];
        parallel_chunk(&l->model,&l->workspace,&l->prompt,tokens,count);
        CU_CHK(G.cuMemcpyDtoH(r->z,l->workspace.logits,(size_t)count*VOCAB*sizeof(float)));
        capture_phase(r,count);
        for(int j=0;j<count;j++) {
            PState q;
            encode_at(r,&q,j);
            if(off+j+1<n) {
                float path[8];
                uint8_t y=input[old+off+j+1];
                daughter_path(r->z+256*j,y,path);
                DScore score=daughter_learn(&l->net,&l->context,path,y,.004f);
                if(!isfinite(score.predicted)) fail_live("invalid prompt update");
                field_store(&r->memory,&q,y);
            } else {
                memcpy(l->last,r->z+256*j,sizeof l->last);
                r->start=q;
            }
        }
        off+=count;
    }
}
// The only evolving states after prefill are the autoregressive state,
// query histories and parser. Trusted phase/value rows stay frozen.
static int generate(Runner *r,int mode,int n,uint8_t *out,int seed,float temp,float penalty,
                    int braces,Timing *t) {
    Live *l=r->l;
    l->session=l->context;
    stream_state_copy(&l->work,&l->prompt);
    r->wm=r->base;r->working=r->tape;
    CState cs=r->cs;
    PState ph=r->start;
    memcpy(r->z,l->last,sizeof l->last);
    Rng rng={(uint64_t)seed*997+7};
    int depth=1,quote=0,escape=0;
    CU_CHK(G.cuCtxSynchronize());
    double start=now_sec();
    int len=0;
    for(;len<n;) {
        int pick=0;
        double before=now_sec();
        if(mode==PARENT_ONLY) {
            for(int i=1;i<256;i++) if(r->z[i]>r->z[pick]) pick=i;
        } else {
            LQuery q;PQuery pq;
            Decoder d={&l->net,&l->session,&r->prior.w,&r->wm,&r->prior.corpus,&cs,NULL,NULL,NULL};
            if(mode>=JOINT) {
                loop_query(&r->p,&r->working,r->loop.steps,&q);
                field_query(&r->memory,&ph,&pq);
                d.loop=&r->loop;d.q=&q;d.phase=&pq;
            }
            t->recall+=now_sec()-before;
            double p[256];
            int full=temp>1e-5f || mode==DENSE;
            Best b=decode(&d,r->z,out,len,penalty,full?p:NULL);
            pick=(int)b.byte;
            if(mode==AUDIT) {
                Best ref=decode(&d,r->z,out,len,penalty,p);
                if(b.mass!=ref.mass||b.byte!=ref.byte||ref.nodes!=255)
                    fail_live("pruning changed the answer");
                full=1;
            }
            if(full) {
                float scores[256];double sum=0;
                for(int j=0;j<256;j++) {
                    scores[j]=(float)(log(fmax(1e-300,p[j]))+b.shift);sum+=p[j];
                }
                if(fabs(sum-1)>1e-10 || !isfinite(sum)) fail_live("bad probability sum");
                int chosen=choose_byte(scores,out,len,temp,penalty,&rng);
                if(temp==0 && pick!=chosen) fail_live("sampler disagrees with greedy");
                pick=chosen;
            }
            t->nodes+=b.nodes;
        }
        t->decisions++;
        if(!pick && braces>=0) break;
        out[len++]=(uint8_t)pick;
        if(braces>0) {
            if(quote) {
                if(escape) escape=0;
                else if(pick==92) escape=1;
                else if(pick==34) quote=0;
            } else if(pick==34) quote=1;
            else if(pick=='{') depth++;
            else if(pick=='}' && --depth==0) break;
        }
        if(mode!=PARENT_ONLY) {
            daughter_advance(&l->session,pick);
            written_advance(&r->wm,pick);
            corpus_prime(&r->prior.corpus,&cs,out+len-1,1);
            if(mode>=JOINT) loop_feed(&r->working,pick,0);
        }
        double next=now_sec();
        t->head+=next-before;
        // Include one state transition per timed decision, even the last.
        if(len<n || braces<0) {
            parallel_chunk(&l->model,&l->workspace,&l->work,&pick,1);
            CU_CHK(G.cuMemcpyDtoH(r->z,l->workspace.logits,256*sizeof(float)));
            if(mode>=JOINT) {
                capture_phase(r,1);encode_at(r,&ph,0);
            }
        }
        t->step+=now_sec()-next;
    }
    t->elapsed+=now_sec()-start;
    return len;
}
static void bench_stream(Runner *r,ByteData data) {
    const char *names[]={"parent","written","joint","exhaustive"};
    uint8_t out[4][256],audit[96];
    Timing warm={0};
    puts("trial,mode,bytes,seconds,bytes_s,step_us,head_us,recall_us,nodes");
    size_t pos=0;
    for(int rep=0;rep<7;rep++) {
        while(pos<data.len) {
            const uint8_t *p=data.data+pos,*nul=memchr(p,0,data.len-pos);
            size_t n=nul?(size_t)(nul-p):data.len-pos;
            pos+=n+1;
            if(n<4097) continue;
            setup(r,p,0,2049);
            break;
        }
        if(!rep) generate(r,AUDIT,sizeof audit,audit,0,0,1.18f,-1,&warm);
        for(int j=0;j<4;j++) {
            int mode=(rep+j)%4;
            Timing t={0};
            int n=generate(r,mode,256,out[mode],0,0,1,-1,&t);
            if(n!=256||t.decisions!=256) fail_live("short benchmark");
            printf("%d,%s,%d,%.8f,%.2f,%.3f,%.3f,%.3f,%.4f\n",rep,names[mode],n,t.elapsed,
                 n/t.elapsed,t.step*1e6/n,t.head*1e6/n,t.recall*1e6/n,(double)t.nodes/n);
            fflush(stdout);
        }
        if(memcmp(out[JOINT],out[DENSE],256)) fail_live("unequal greedy rollouts");
    }
}
static int repeats(const uint8_t *s,int n) {
    for(int i=0;i+32<=n;i++) for(int j=i+16;j+16<=n;j++) if(!memcmp(s+i,s+j,16)) return 1;
    return 0;
}
static void live_eval(Runner *r,ByteData data,int code) {
    Timing t={0};unsigned num=0;
    if(!code) puts("file_start,target,arm,prefix,bytes,repeated16");
    for(size_t f=0;f<data.len;) {
        const uint8_t *p=data.data+f,*nul=memchr(p,0,data.len-f);
        size_t n=nul?(size_t)(nul-p):data.len-f;
        if(code) {
            if(!n || !nul) fail_live("bad code prompt");
            setup(r,p,0,n);
            for(int j=0;j<8;j++) {
                uint8_t ans[180];
                int count=generate(r,JOINT,180,ans,j,j?.40f:0,1.18f,1,&t);
                if(fwrite(ans,1,count,stdout)!=(size_t)count || fputc(0,stdout)==EOF) fail_live("cannot save");
            }
        } else if(n>=2*SEQ+1) {
            int off=SEQ+(n-1)%SEQ,context=SEQ-SCORED+1;
            setup(r,p,off,context);
            uint8_t ans[2][NCONT];int count[2];
            for(int j=0;j<2;j++)
                count[j]=generate(r,j?JOINT:WRITTEN_ONLY,NCONT,ans[j],0,0,1,0,&t);
            for(int j=0;j<2;j++) {
                int k=0;
                while(k<count[j] && ans[j][k]==p[off+context+k]) k++;
                printf("%zu,%zu,%s,%d,%d,%d\n",f,f+off+context,j?"joint":"written",k,count[j],repeats(ans[j],count[j]));
            }
        } else {f+=n+1;continue;}
        f+=n+1;
        if(++num%10==0) {fflush(stdout);fprintf(stderr,"prompts %u (%.1fs)\n",num,t.elapsed);}
    }
    if(num!=(code?18:231)) fail_live("wrong prompt count");
    fprintf(stderr,"%u prompts, %u decisions, %.1fs\n",num,t.decisions,t.elapsed);
}
#include "swap.h"
int main(int argc,char **argv) {
    if(argc<3 || argc>4 || (strcmp(argv[2],"42") && strcmp(argv[2],"43") && strcmp(argv[2],"44")))
        fail_live("usage: live bench|complete|suite|swap|gen SEED [PROMPT_FILE]");
    char path[256];
    Runner *r=calloc(1,sizeof *r);
    if(!r || !(r->l=calloc(1,sizeof *r->l))) fail_live("out of memory");
    loop_compile(&r->p);
    snprintf(path,sizeof path,"runs/loop/models/joint.m3.%s.bin",argv[2]);
    if(loop_load(&r->loop,path)) fail_live("invalid loop readout");
    snprintf(path,sizeof path,"runs/written/models/m3.%s.full.bin",argv[2]);
    load_written(&r->prior,W_ALL,path,"runs/written/index/corpus.bin");
    snprintf(path,sizeof path,"runs/daughter/models/m3.spinor.%s.bin",argv[2]);
    start_live(r->l,path);
    init_local();
    if(r->l->model.cfg.dim!=256 || r->l->workspace.max_T<NT) fail_live("wrong M3 layout");
    int bench=!strcmp(argv[1],"bench"),code=!strcmp(argv[1],"suite"),gen=!strcmp(argv[1],"gen");
    if(argc==4 && !strcmp(argv[1],"swap")) {
        swap_trial(r,argv[3]);
        stop_live(r->l);munmap((void*)r->prior.index.data,r->prior.index.size);free(r);return fflush(stdout)!=0;
    }
    if((argc==4)!=gen || !(gen || bench || code || !strcmp(argv[1],"complete")))
        fail_live("bad command");
    ByteData data=data_open(gen?argv[3]:code?"runs/daughter/test/prompts.bin":bench?"data/blood_val.bin":"data/blood_test.bin");
    if(bench) bench_stream(r,data);
    else if(gen) {
        if(!data.len || memchr(data.data,0,data.len)) fail_live("expected plain text");
        setup(r,data.data,0,data.len);
        uint8_t out[256];Timing t={0};
        int len=generate(r,JOINT,256,out,0,0,1,0,&t);
        if(fwrite(out,1,len,stdout)!=(size_t)len) fail_live("cannot write generation");
    } else live_eval(r,data,code);
    data_close(&data);
    stop_live(r->l);
    munmap((void *)r->prior.index.data,r->prior.index.size);
    free(r);
    return fflush(stdout)!=0;
}

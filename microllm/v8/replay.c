// Re-evaluate a fixed subset without overwriting the original artifacts.
#define main archived_main
#include "../v7/analytic_subopt_bus.c"
#undef main
#include "windows.h"
#include <sys/stat.h>
#include <unistd.h>
enum {NP=5};
typedef struct {int D,H,pr;const char *name;} Replay;
static const Replay cases[NP]={
    {8,1,0,"small"},{8,1,PR_HASH_LM,"small_hash"},{8,1,PR_BOTH,"small_both"},
    {48,3,0,"wide"},{48,3,PR_HASH_LM,"wide_hash"}
};
static double base_only(const uint8_t *x,int pr){
    if(pr==PR_HASH_LM)return hlm_eval_seq(&g_hlm,x,AT,NULL);
    size_t off=0;
    return eval_fv_standalone(x,&off,1,g_tau_fv);
}
static void evaluate(const char *dir,const char *name,const char *split,const ALayout *m,
                     const float *p,int pr,const uint8_t *b,size_t len){
    Document *d;int nd=documents(b,len,&d,0);assert(nd>0);
    Slice *w=malloc((4*nd+64)*sizeof *w);assert(w);
    int n=0,meta=0;
    for(int i=0;i<nd && n<64;i++)if(d[i].end-d[i].start>=AT+2){
        w[n++]=(Slice){i,-1,d[i].start};size_t h=d[i].body-d[i].start;
        meta+=h?((h-1<AT)?h-1:AT):0;
    }
    assert(n==64);n+=interior(d,nd,AT,AT,4,w+64);
    double *r=calloc(2*n,sizeof *r);assert(r);
    #pragma omp parallel for schedule(dynamic,4)
    for(int i=0;i<n;i++){
        const uint8_t *x=b+w[i].offset; assert(w[i].offset+AT<d[w[i].id].end);
        double a=m?a_seq_fwd_bwd(m,p,NULL,x,AT,pr,0):base_only(x,pr);
        r[i*2]=a;
        r[i*2+1]=m&&pr?a_seq_fwd_bwd(m,p,NULL,x,AT,0,0):a;
        assert(isfinite(a+r[i*2+1]));
    }
    char path[512];snprintf(path,sizeof path,"%s/%s.%s.csv",dir,name,split);
    FILE *f=fopen(path,"w");assert(f);
    fprintf(f,"file,slot,start,bpb,unplug\n");
    double raw=0,body=0,un=0;
    for(int i=0;i<n;i++){
        if(i<64)raw+=r[2*i];else{body+=r[2*i];un+=r[2*i+1];}
        fprintf(f,"%d,%d,%zu,%.10f,%.10f\n",w[i].id,w[i].slot,w[i].offset,r[2*i],r[2*i+1]);
    }
    if(fclose(f)!=0)exit(1);
    printf("%-11s %-5s old64 %.7f framing %d/8192 body[%d] %.7f unplug %.7f\n",name,split,raw/64,meta,n-64,body/(n-64),un/(n-64));fflush(stdout);
    free(r);free(w);free(d);
}
int main(int argc,char**argv){
    if(argc!=2){fprintf(stderr,"replay OUTPUT_DIR\n");return 1;}
    setvbuf(stdout,NULL,_IOLBF,0);
    const char *dir=argv[1];
    size_t n=64u<<20,nv,nt;
    FILE *f=fopen("data/blood_train_v5.bin","rb");assert(f);
    uint8_t *tr=malloc(n);assert(tr&&fread(tr,1,n,f)==n);fclose(f);
    uint8_t *va=load_file("data/blood_val.bin",&nv), *te=load_file("data/blood_test.bin",&nt);
    FIdx files=idx_files(tr,n);
    printf("slot %zu hash %zu FV %zu train files %d\n",sizeof(HSlot),sizeof(HSlot)*(1u<<HLM_BITS)+sizeof(g_hlm.uni),sizeof(g_W_fv),files.n);
    fit_closed_form_ridge(tr,files.offs,files.n<3600?files.n:3600,50,g_W_fv);
    g_tau_fv=14.f; // validation setting already selected by original run
    hlm_fit(&g_hlm,tr,16u<<20);
    for(int i=0;i<NP+2;i++){
        ALayout layout={0};float *p=NULL;int pr=0;const char* name;
        if(i<NP){
            const Replay *c=cases+i;pr=c->pr;name=c->name;
            layout=make_alayout(c->D,c->H,2*c->D);
            size_t np=layout.n_params;
            p=calloc(np,4);assert(p);
            char path[512];snprintf(path,sizeof path,"%s/%s.f32",dir,name);
            f=fopen(path,"rb");
            if(f){
                assert(fread(p,4,np,f)==np && fgetc(f)==EOF);fclose(f);
            }else{
                float *m1=calloc(np,4),*v2=calloc(np,4),*g=calloc(np,4),*gt[16];assert(m1&&v2&&g);
                for(int k=0;k<16;k++){gt[k]=calloc(np,4);assert(gt[k]);}
                init_aparams(&layout,p,42);
                Rng br={1337};double st=now_s();
                for(int j=1;j<=1000;j++){
                    size_t off[AB];
                    for(int k=0;k<AB;k++)off[k]=files.offs[rng_u64(&br)%(size_t)files.n];
                    float lr=3.0e-3f;
                    lr=j<=100?lr*(float)j/100.f:j<=800?lr:lr*(.1f+.9f*(float)(1000-j)/200.f);
                    double loss=run_abatch(&layout,p,g,gt,tr,off,AB,pr,1);assert(isfinite(loss));
                    adamw(p,g,m1,v2,np,lr,j);
                }
                printf("fit %-11s n=%zu sec=%.3f FV=%.6g HLM=%.6g\n",name,np-2,now_s()-st,p[layout.g_fv],p[layout.g_hlm]);
                f=fopen(path,"wbx");assert(f&&fwrite(p,4,np,f)==np);if(fclose(f))return 1;
                for(int k=0;k<16;k++)free(gt[k]);
                free(v2);free(m1);free(g);
            }
        }else{pr=i==NP?PR_HASH_LM:PR_FISHER_RIDGE;name=i==NP?"hash":"fv";}
        evaluate(dir,name,"val",p?&layout:NULL,p,pr,va,nv);
        evaluate(dir,name,"test",p?&layout:NULL,p,pr,te,nt);
        free(p);
    }
    free(files.offs);free(tr);free(va);free(te);free(g_hlm.tab);
}

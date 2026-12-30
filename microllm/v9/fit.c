// Deterministic experiments on the two-layer complex core. Run in microllm.
#include "port.h"
#include <sys/stat.h>

static void select_law(const char *name) {
    for(size_t i=0;i<sizeof law_name/sizeof *law_name;i++){
        if(!strcmp(name,law_name[i])){law=i;return;}
    }
    fprintf(stderr,"unknown law: %s\n",name); exit(2);
}
static void save9(const char *prefix,const float *p,size_t n){
    char buf[512]; assert(strlen(prefix)<sizeof buf-8);
    sprintf(buf,"%s.f32",prefix); FILE *f=fopen(buf,"wbx");
    assert(f && fwrite(p,4,n,f)==n && !fclose(f));
    _Float16 *half=malloc(n*2);assert(half);
    for(size_t i=0;i<n;i++){
        half[i]=(_Float16)p[i];
        assert(isfinite((float)half[i]));
    }
    sprintf(buf,"%s.f16",prefix); f=fopen(buf,"wbx");
    assert(f && fwrite(half,2,n,f)==n && !fclose(f));free(half);
}
static void train9(const SModel *m,float *p,int seed,const uint8_t *tr,int rows) {
    assert(rows>=FIT && rows % BATCH==0);
    init_smodel(m,p,seed);
    const int steps=rows/BATCH;
    float *g=calloc(m->np,4),*mom=calloc(m->np,4),*sq=calloc(m->np,4);
    assert(g && mom && sq);
    float *local[BATCH]; VScratch *w[BATCH];
    for(int i=0;i<BATCH;i++){
        local[i]=calloc(m->np,4);w[i]=calloc(1,sizeof(VScratch));assert(local[i]&&w[i]);
    }
    double t0=now_s(),acc=0,bp[BATCH];
    const int cuts=steps/10;
    for(int step=1;step<=steps;step++){
        #ifdef FAST9
        prepare9(&m->m,p);
        #endif
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<BATCH;i++){
                int t=(step-1)*BATCH+i;
                int row=t/2+(t&1)*(rows/2);
                bp[i]=eval_seq(m,p,local[i],w[i],tr+(size_t)row*STRIDE,NULL);
            }
            #pragma omp for schedule(static)
            for(size_t j=0;j<m->np;j++){
                float s=0;
                for(int i=0;i<BATCH;i++)s+=local[i][j];
                g[j]=s*(1.0f/BATCH);
            }
        }
        for(int i=0;i<BATCH;i++){assert(isfinite(bp[i]));acc+=bp[i]/BATCH;}
        float lr=0.003f;
        const int tail=steps/5;
        lr=step<=100?lr*(float)step/100.0f:step<=steps-tail?lr:lr*(0.1f+0.9f*(float)(steps-step)/tail);
        adamw(p,g,mom,sq,m->np,lr,step);
        if(step%cuts==0){
            printf("train %s %d %d %.7f %.3f\n",law_name[law],seed,step,acc/cuts,now_s()-t0);
            acc=0;
        }
    }
    #ifdef FAST9
    unprepare9();
    #endif
    double elapsed=now_s()-t0;
    printf("fit %s %d rows=%d active=%zu wall=%.5f tps=%.0f\n",
        law_name[law],seed,rows,m->active,elapsed,(double)rows*LENGTH/elapsed);
    for(int i=0;i<BATCH;i++){free(w[i]);free(local[i]);}
    free(g);free(mom);free(sq);
}

#ifndef JOINT9
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    int n;uint8_t *tr=load_spans("train",&n);assert(n==FIT+SPARE);
    SModel m=make_smodel("r8bus_spin4_kr");
    if(argc==2 && !strcmp(argv[1],"verify")){
        for(size_t j=0;j<sizeof law_name/sizeof *law_name;j++){
            law=j;m.name=law_name[j];verify_smodel(&m,tr);
        }
        free(tr);return 0;
    }
    if(argc!=3 && argc!=5){
        fputs("usage: fit LAW SEED [PACK_BIN OUT_PREFIX] or fit verify\n",stderr);
        return 2;
    }
    select_law(argv[1]); m.name=law_name[law];int seed=atoi(argv[2]); assert(seed>0);
    int rows=FIT;
    char prefix[400],file[512];
    if(argc==5){
        size_t size;free(tr);tr=load_file(argv[3],&size);assert(size%STRIDE==0);
        rows=size/STRIDE;
        if(rows==FIT+SPARE){
            fprintf(stderr,"refusing the combined training/calibration pack. Omit the pack argument for 16k.\n");
            return 2;
        }
        assert(strlen(argv[4])<sizeof prefix);strcpy(prefix,argv[4]);
    }else snprintf(prefix,sizeof prefix,"runs/v9/model/%s_%d",m.name,seed);
    snprintf(file,sizeof file,"%s.f32",prefix);assert(access(file,F_OK));
    snprintf(file,sizeof file,"%s.f16",prefix);assert(access(file,F_OK));
    printf("run %s seed=%d threads=%d rows=%d\n",m.name,seed,omp_get_max_threads(),rows);
    float *p=calloc(m.np,4); assert(p); train9(&m,p,seed,tr,rows);
    save9(prefix,p,m.np);
    uint8_t *val=load_spans("val",&n);
    snprintf(file,sizeof file,"%s.val.csv",prefix);
    double vb=score_split(&m,p,"val",val,n,file);
    printf("validation %s %d n=%d bpb=%.9f\n",m.name,seed,n,vb);
    free(p);free(val);free(tr);
}
#endif

// Train on each matched span exactly once. Models share examples and order.
// Example-local gradients are reduced in fixed order regardless of scheduling.
#include "model.h"
#include <errno.h>
static void verify(const Model *a,const uint8_t *x,const Program *pm){
    Workspace *w=calloc(1,sizeof *w);float *p=calloc(a->np,4),*g=calloc(a->np,4);
    size_t bytes=LENGTH*256*sizeof(float);
    float *b=malloc(bytes),*c=malloc(bytes);assert(w&&p&&g&&b&&c);
    initialize(a,p,777);
    double raw=run_one(a,p,NULL,w,x,NULL,b);
    double attached=run_one(a,p,NULL,w,x,pm,c);
    assert(raw==attached&&!memcmp(b,c,bytes));
    p[a->gate]=.41f;
    double loss=run_one(a,p,g,w,x,pm,b);assert(isfinite(loss));
    // Flip unseen inputs including the label at the tested boundary.
    for(int t=0;t<LENGTH;t+=7){
        uint8_t other[STRIDE];memcpy(other,x,STRIDE);
        for(int j=t+1;j<STRIDE;j++)other[j]=other[j]==1?2:1;
        run_one(a,p,NULL,w,other,pm,c);
        assert(!memcmp(b,c,(t+1)*256*sizeof(float)));
    }
    // Largest derivatives outside the new gate provide stable numerical probes.
    size_t emb=0,other=a->m.L[0].wqr;
    for(size_t i=0;i<a->m.L[0].n1;i++)if(fabsf(g[i])>fabsf(g[emb]))emb=i;
    for(size_t i=a->m.L[0].wqr;i<a->gate;i++)if(fabsf(g[i])>fabsf(g[other]))other=i;
    size_t sel[]={a->gate,emb,other};
    double max_rel=0;
    for(int k=0;k<3;k++){
        size_t i=sel[k];float old=p[i],eps=.001f;
        p[i]=old+eps;double hi=run_one(a,p,NULL,w,x,pm,NULL)*M_LN2;
        p[i]=old-eps;double lo=run_one(a,p,NULL,w,x,pm,NULL)*M_LN2;
        p[i]=old;
        double fd=(hi-lo)/((double)(old+eps)-(double)(old-eps));
        double rel=fabs(fd-g[i])/fmax(.002,fabs(fd)+fabs(g[i]));
        max_rel=fmax(max_rel,rel);
        if(rel>=.01)fprintf(stderr,"%s probe %zu fd %.9g grad %.9g rel %.5f\n",a->family,i,fd,g[i],rel);
        assert(isfinite(fd)&&rel<.01);
    }
    printf("verify %s: zero gain identical, 19 prefix tests, grad rel %.6g, gain gradient %.6g\n",a->family,max_rel,g[a->gate]);
    free(p);free(w);free(g);free(b);free(c);
}
static void save(const char *name,const void *b,size_t len){
    char tmp[512];snprintf(tmp,sizeof tmp,"%s.tmp.%ld",name,(long)getpid());
    FILE *o=fopen(tmp,"wbx");assert(o&&fwrite(b,1,len,o)==len);
    assert(!fclose(o)&&!link(tmp,name)&&!unlink(tmp));
}
int main(int argc,char **argv){
    if(argc!=6){fprintf(stderr,"fit MODEL SEED BUDGET_KIB ATTACH_PERCENT OUTPUT_STEM\n");return 2;}
    setvbuf(stdout,NULL,_IOLBF,0);
    Model m=config(argv[1]);int seed=atoi(argv[2]),budget=atoi(argv[3]),pct=atoi(argv[4]);
    assert(seed>0&&(pct==0||pct==50||pct==100)&&(!pct==!budget));
    int rows;uint8_t *b=spans("train",&rows);assert(rows==FIT+SPARE);
    Program *pf[2];for(int f=0;f<2;f++)pf[f]=load_mem(f,budget?budget:64);
    verify(&m,b,pf[1]);
    if(!strcmp(argv[5],"verify")){free(pf[0]);free(pf[1]);free(b);return 0;}
    char path[512];snprintf(path,sizeof path,"%s.f32",argv[5]);assert(access(path,F_OK)&&errno==ENOENT);
    float *p=calloc(m.np,4),*g=calloc(m.np,4),*mom=calloc(m.np,4),*sq=calloc(m.np,4);
    assert(p&&g&&mom&&sq);
    float *local[BATCH];Workspace *w[BATCH];
    for(int i=0;i<BATCH;i++){local[i]=calloc(m.np,4);w[i]=calloc(1,sizeof(Workspace));assert(local[i]&&w[i]);}
    initialize(&m,p,seed);
    Rng dr={408419};Item *it=calloc(FIT,sizeof *it);assert(it);
    int used=0;
    for(int t=0;t<FIT;t++){
        int fold=t&1;
        int use=(int)(rng_u64(&dr)%100)<pct;
        it[t]=(Item){t/2+fold*(FIT/2),use?pf[1-fold]:NULL};used+=use;
    }
    printf("fit %s seed=%d labels=%d active=%zu physical=%zu gate=%zu KiB=%d attached=%d threads=%d\n",
           m.family,seed,FIT*LENGTH,m.active+!!pct,m.np,m.gate,budget,used,omp_get_max_threads());
    double start=now_s(),sum=0,chunk=0;
    for(int step=1;step<=FIT/BATCH;step++){
        double bp[BATCH];
        #pragma omp parallel
        {
            #pragma omp for schedule(dynamic,1)
            for(int i=0;i<BATCH;i++){
                Item row=it[(step-1)*BATCH+i];
                bp[i]=run_one(&m,p,local[i],w[i],b+row.row*STRIDE,row.program,NULL);
            }
            #pragma omp for schedule(static)
            for(size_t j=0;j<m.np;j++){
                float s=0;for(int i=0;i<BATCH;i++)s+=local[i][j];
                g[j]=s*(1.f/BATCH);
            }
        }
        for(int i=0;i<BATCH;i++){assert(isfinite(bp[i]));chunk+=bp[i]/BATCH;}
        float lr=.003f;
        lr=step<=100?lr*(float)step/100.f:step<=800?lr:lr*(.1f+.9f*(float)(1000-step)/200.f);
        adamw(p,g,mom,sq,m.np,lr,step);
        if(step%100==0){
            printf("step %d bpb %.7f gate %.8f wall %.3f\n",step,chunk/100,p[m.gate],now_s()-start);
            sum+=chunk;chunk=0;
        }
    }
    double elapsed=now_s()-start;
    for(size_t i=0;i<m.np;i++)assert(isfinite(p[i]));
    printf("done %s %d %d %d %zu %.9f %.8f %.3f %.2f\n",m.family,seed,budget,pct,m.active+!!pct,p[m.gate],sum/(FIT/BATCH),elapsed,(double)FIT*LENGTH/elapsed);
    _Float16 *half=malloc(2*m.np);assert(half&&sizeof *half==2);
    for(size_t i=0;i<m.np;i++){half[i]=(_Float16)p[i];assert(isfinite((float)half[i]));}
    char fp16[512];snprintf(fp16,sizeof fp16,"%s.f16",argv[5]);
    save(fp16,half,m.np*2);save(path,p,m.np*4);
    for(int i=0;i<BATCH;i++){free(w[i]);free(local[i]);}
    free(half);free(p);free(g);free(mom);free(sq);free(it);free(pf[0]);free(pf[1]);free(b);
}

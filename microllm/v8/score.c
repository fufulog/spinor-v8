// Score every attachment on the same unmodified neural readout per window.
#include "model.h"
#include "transport.h"
enum { LEVELS=3 };
static const int budgets[LEVELS]={64,256,1024};
typedef struct {
    double off,attached,wrong,mix,wrong_mix,half_off,half_attached;
    double prior[LEVELS],frozen[LEVELS],bayes[LEVELS],hit[LEVELS];
} Score;
static void read_arrays(const char *stem,const Model *a,float *p,float *half){
    char path[512];
    snprintf(path,sizeof path,"%s.f32",stem);
    FILE *f=fopen(path,"rb");assert(f&&fread(p,4,a->np,f)==a->np&&fgetc(f)==EOF&&!fclose(f));
    snprintf(path,sizeof path,"%s.f16",stem);
    f=fopen(path,"rb");assert(f);
    for(size_t i=0;i<a->np;i++){
        _Float16 v;assert(fread(&v,2,1,f)==1);half[i]=(float)v;
        assert(isfinite(p[i])&&half[i]==(float)(_Float16)p[i]);
    }
    assert(fgetc(f)==EOF&&!fclose(f));
}
static Fit fit_gain(const uint8_t *data,const float *z,const Program *pm){
    size_t n=(size_t)SPARE*LENGTH;
    Example *es=malloc(n*sizeof *es);assert(es);
    #pragma omp parallel for schedule(static)
    for(int i=0;i<SPARE;i++){
        const uint8_t *x=data+(size_t)i*STRIDE;uint64_t h=0;
        for(int t=0;t<LENGTH;t++){
            size_t j=i*LENGTH+t;int y=x[t+1];
            double pr[256];
            distribution(z+j*256,y,pr);
            h=push8(h,x[t]);Correction c;pread8(pm,h,&c);
            make_example(&es[j],&c,pr,y,0);
        }
    }
    Fit f=calibrate(es,n);free(es);return f;
}
static Score score_span(const Model *m,const uint8_t *x,Program **pm,const Fit *fits,
                        const float *p,const float *half,Workspace *ws,float *logits,float *lh,
                        int budget,int check){
    Score result={0};
    double plain=run_one(m,p,NULL,ws,x,NULL,logits);
    double hplain=run_one(m,half,NULL,ws,x,NULL,lh);
    double odds=0,badodds=0,fo[LEVELS]={0};uint64_t h=0;
    double g=budget?p[m->gate]:fits[0].gain;
    double gh=budget?half[m->gate]:fits[0].gain;
    for(int t=0;t<LENGTH;t++){
        int y=x[t+1];h=push8(h,x[t]);double pr[256],ph[256];
        double nll=distribution(logits+t*256,y,pr),nh=distribution(lh+t*256,y,ph);
        result.off+=nll;result.half_off+=nh;
        for(int k=0;k<LEVELS;k++){
            Correction c;pread8(pm[k],h,&c);Example e;
            make_example(&e,&c,pr,y,0);
            double z=advantage(&e,fits[k].gain);
            result.prior[k]+=prior_nll(pm[k],&c,&e,y);
            result.hit[k]+=c.n>0;
            result.frozen[k]+=nll-z;
            result.bayes[k]+=nll-update_mix(&fo[k],z);
            if((budget?budget:64)==budgets[k]){
                double r=advantage(&e,g);
                result.attached+=nll-r;result.mix+=nll-update_mix(&odds,r);
                make_example(&e,&c,pr,y,0x5a);
                double a=advantage(&e,g);
                result.wrong+=nll-a;result.wrong_mix+=nll-update_mix(&badodds,a);
                make_example(&e,&c,ph,y,0);
                result.half_attached+=nh-advantage(&e,gh);
            }
        }
    }
    double sc=1/(LENGTH*M_LN2);
    assert(fabs(result.off*sc-plain)<1e-5&&fabs(result.half_off*sc-hplain)<1e-5);
    assert(fabs((result.off-result.mix)-(softp8(odds)-M_LN2))<1e-8);
    assert(fabs((result.off-result.wrong_mix)-(softp8(badodds)-M_LN2))<1e-8);
    assert(result.mix<=fmin(result.off,result.attached)+M_LN2+1e-8);
    assert(result.wrong_mix<=fmin(result.off,result.wrong)+M_LN2+1e-8);
    if(check){
        float *copy=malloc(m->np*4);assert(copy);memcpy(copy,p,m->np*4);copy[m->gate]=g;
        int k=budget==1024?2:budget==256?1:0;
        double direct=run_one(m,copy,NULL,ws,x,pm[k],NULL);
        assert(fabs(direct-result.attached*sc)<1e-5);
        run_one(m,copy,NULL,ws,x,NULL,lh);
        assert(!memcmp(lh,logits,LENGTH*256*4));free(copy);
    }
    return result;
}
static void evaluate(const Model *m,const float *p,const float *half,Program **pm,
                    const Fit *fits,const char *out,const char *name,int budget){
    int rows;uint8_t *b=spans(name,&rows);
    Score *all=calloc(rows,sizeof *all);assert(all);
    #pragma omp parallel
    {
        Workspace *ws=calloc(1,sizeof *ws);
        float *trace=malloc(LENGTH*256*8);assert(ws&&trace);
        #pragma omp for schedule(dynamic,2)
        for(int i=0;i<rows;i++)
            all[i]=score_span(m,b+STRIDE*i,pm,fits,p,half,ws,trace,trace+LENGTH*256,budget,i<4);
        free(ws);free(trace);
    }
    char path[512];snprintf(path,sizeof path,"%s.%s.csv",out,name);
    FILE *f=fopen(path,"wx");assert(f);
    fprintf(f,"row,core,on,wrong,mix,wrong_mix,half_core,half_on");
    for(int k=0;k<LEVELS;k++)fprintf(f,",q%d,post%d,postmix%d,hit%d",budgets[k],budgets[k],budgets[k],budgets[k]);
    fputs("\n",f);
    double core=0,on=0,mix=0,wrong=0,wm=0,hon=0,post=0;
    double sc=1/(LENGTH*M_LN2);
    for(int i=0;i<rows;i++){
        Score r=all[i];
        core+=r.off;on+=r.attached;mix+=r.mix;wrong+=r.wrong;wm+=r.wrong_mix;hon+=r.half_attached;
        post+=r.frozen[0];
        fprintf(f,"%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f",i,r.off*sc,r.attached*sc,r.wrong*sc,r.mix*sc,
                r.wrong_mix*sc,r.half_off*sc,r.half_attached*sc);
        for(int k=0;k<LEVELS;k++)fprintf(f,",%.10f,%.10f,%.10f,%.8f",r.prior[k]*sc,r.frozen[k]*sc,r.bayes[k]*sc,r.hit[k]/LENGTH);
        fputs("\n",f);
    }
    assert(!fclose(f));sc/=rows;
    printf("result %s %s core %.7f on %.7f mix %.7f wrong %.7f wm %.7f half_on %.7f post64 %.7f\n",
           m->family,name,core*sc,on*sc,mix*sc,wrong*sc,wm*sc,hon*sc,post*sc);
    free(b);free(all);
}
int main(int argc,char **argv){
    if(argc!=7){fprintf(stderr,"score MODEL SEED BUDGET PERCENT OUTPUT_STEM CHECKPOINT_STEM\n");return 2;}
    setvbuf(stdout,NULL,_IOLBF,0);
    double t0=now_s();
    Model m=config(argv[1]);int budget=atoi(argv[3]);assert(!budget||budget==64||budget==256||budget==1024);
    float *p=malloc(m.np*4),*half=malloc(m.np*4);assert(p&&half);
    read_arrays(argv[6],&m,p,half);
    int n;uint8_t *tr=spans("train",&n);assert(n==FIT+SPARE);
    const uint8_t *data=tr+FIT*STRIDE;
    float *trace=malloc((size_t)SPARE*LENGTH*256*4);assert(trace);
    #pragma omp parallel
    {
        Workspace *w=calloc(1,sizeof *w);assert(w);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<SPARE;i++)run_one(&m,p,NULL,w,data+i*STRIDE,NULL,trace+(size_t)i*LENGTH*256);
        free(w);
    }
    Program *pm[LEVELS];Fit fits[LEVELS];
    char path[512];snprintf(path,sizeof path,"%s.params.csv",argv[5]);
    FILE *f=fopen(path,"wx");assert(f);
    fprintf(f,"kib,raw_bytes,active_params,physical_params,learned_gate,calibrated_gate,derivative,curvature,iterations\n");
    for(int k=0;k<LEVELS;k++){
        pm[k]=load_mem(2,budgets[k]);
        fits[k]=fit_gain(data,trace,pm[k]);
        Fit a=fits[k];
        fprintf(f,"%d,%zu,%zu,%zu,%.10g,%.12g,%.8g,%.8g,%d\n",budgets[k],psize(pm[k]->buckets),
                m.active+!!budget,m.np,p[m.gate],a.gain,a.grad,a.hess,a.iterations);
    }
    assert(!fclose(f));free(trace);free(tr);
    evaluate(&m,p,half,pm,fits,argv[5],"val",budget);
    evaluate(&m,p,half,pm,fits,argv[5],"test",budget);
    free(p);free(half);
    for(int k=0;k<LEVELS;k++)free(pm[k]);
    printf("seconds %.3f\n",now_s()-t0);
}

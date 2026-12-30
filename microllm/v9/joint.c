#include "fit.c"

static void policy9(const char *name){
    if(!strcmp(name,"ordinary"))objective9=UNMODIFIED;
    else if(!strcmp(name,"fixed"))objective9=FIXED;
    else if(!strcmp(name,"detached"))objective9=STOP_GRAD;
    else if(!strcmp(name,"pilot"))objective9=PILOT;
    else{fprintf(stderr,"unknown objective '%s'\n",name);exit(2);}
    training_rates=prior9(2);
    if(objective9==PILOT){
        FILE *f=fopen("runs/v9/scores/local_bare_all_42.rates","rb");
        assert(f&&!fseek(f,sizeof(Rates),SEEK_SET)&&fread(&training_rates,sizeof(Rates),1,f)==1);
        assert(fgetc(f)==EOF&&!fclose(f));
    }
}
static void verify_backbone(const SModel *m,const uint8_t *x){
    VScratch *w=calloc(1,sizeof *w);
    float *p=calloc(m->np,4),*g=calloc(m->np,4);
    assert(p&&g&&w);
    init_smodel(m,p,777);
    prepare9(&m->m,p);
    eval_seq(m,p,g,w,x,NULL);
    const size_t offsets[]={m->m.emb_r,m->m.L[0].wqr,m->m.L[0].wvr,m->m.L[1].w3r,m->m.norm_f};
    const size_t len[]={VD*VVOC,VD*VD,VD*VD,VD*VF,VD};
    double worst=0;
    for(int k=0;k<5;k++){
        size_t pos=offsets[k];
        for(size_t j=offsets[k];j<offsets[k]+len[k];j++)if(fabsf(g[j])>fabsf(g[pos]))pos=j;
        float orig=p[pos],eps=k?3e-4f:5e-5f;
        p[pos]=orig+eps;prepare9(&m->m,p);double plus=eval_seq(m,p,NULL,w,x,NULL)*M_LN2;
        p[pos]=orig-eps;prepare9(&m->m,p);double minus=eval_seq(m,p,NULL,w,x,NULL)*M_LN2;
        p[pos]=orig;
        double fd=(plus-minus)/((double)(orig+eps)-(double)(orig-eps));
        double err=fabs(fd-g[pos])/fmax(.002,fabs(fd)+fabs(g[pos]));
        printf("weight block=%d analytic=%.8g fd=%.8g error=%.4g\n",k,g[pos],fd,err);
        worst=fmax(worst,err);
    }
    assert(worst<.02);
    unprepare9();free(p);free(g);free(w);
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc!=6 && argc!=2){
        fputs("usage: joint verify | joint LOSS LAW SEED short|expanded OUT_PREFIX\n",stderr);
        return 2;
    }
    SModel m=make_smodel("r8bus_spin4_kr");
    if(argc==2){
        assert(!strcmp(argv[1],"verify"));
        int n;uint8_t *x=load_spans("train",&n);assert(n==18000);
        policy9("fixed");law=NORMALIZED;verify_smodel(&m,x);verify_backbone(&m,x);
        policy9("pilot");law=AFFINE;verify_smodel(&m,x);verify_backbone(&m,x);
        free(x);return 0;
    }
    policy9(argv[1]);select_law(argv[2]);int seed=atoi(argv[3]);assert(seed>0);
    int rows=FIT,n=0;
    uint8_t *tr;
    if(!strcmp(argv[4],"short")){tr=load_spans("train",&n);assert(n==18000);}
    else{
        assert(!strcmp(argv[4],"expanded"));size_t len;
        tr=load_file("runs/v9/expanded.bin",&len);rows=128000;assert(len==(size_t)rows*STRIDE);
    }
    char path[512];assert(strlen(argv[5])<450);
    snprintf(path,sizeof path,"%s.f32",argv[5]);assert(access(path,F_OK));
    snprintf(path,sizeof path,"%s.f16",argv[5]);assert(access(path,F_OK));
    printf("training objective=%s law=%s seed=%d rows=%d\n",argv[1],argv[2],seed,rows);
    float *p=calloc(m.np,4);assert(p);
    train9(&m,p,seed,tr,rows);
    free(tr);save9(argv[5],p,m.np);
    uint8_t *val=load_spans("val",&n);
    const char *methods[]={"ordinary","fixed","pilot"};
    for(int j=0;j<3;j++){
        policy9(methods[j]);
        snprintf(path,sizeof path,"%s.%s.val.csv",argv[5],methods[j]);
        double bp=score_split(&m,p,"val",val,n,path);
        printf("validation %s n=%d bpb=%.9f\n",methods[j],n,bp);
    }
    free(p);free(val);
}

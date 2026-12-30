// File-only replication, disjoint from any sibling memory for the prior.
#define main old_repo_main
#include "repo_memory.c"
#undef main
#define STUDY9_LIB
#include "study.c"

enum {CAP9=65536, NUM_HIST=3};
static const int past9[NUM_HIST]={0,4096,CAP9};
static void fit_file(const PanelRM *s,double coef[NF]) {
    const int n=s->n*T7;
    Site3 *pts=calloc(n,sizeof(Site3));assert(pts);
    #pragma omp parallel
    {
        float *lg=malloc(T7*256*4);assert(lg);
        Bank64 file;b64_init(&file);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s->n;i++){
            const TargetRM *t=s->a+i;read_rm(s,i,lg);
            size_t take=t->pre_len<CAP9?t->pre_len:CAP9;
            b64_reset(&file);b64_feed(&file,t->x-take,take);Working local={0};
            for(int j=0;j<T7;j++){
                int y=t->x[j+1];const float *z=lg+j*256;
                double p[256];distribution(z,y,p);
                working_observe(&local,t->x[j]);
                Match cur=working_query(&local,t->x+j,j+1,0);
                Match mf=b64_query(&file,t->x+j,j+1,j+1);
                make_site3(&pts[i*T7+j],&cur,&mf,NULL,z,p,y,s->w);
            }
        }
        free(lg);b64_free(&file);
    }
    Route3 r={n,2,26,0,1e-5,pts};
    verify3(&r);convex_fit(obj3,&r,26,coef,"file26");
    free(pts);
}
static void bank_cases(const PanelRM *s,Cases9 d[4],const double filec[NF]) {
    WarmGates wg;
    char path[256];snprintf(path,sizeof path,"runs/v8/working/warm_gates.%d.bin",s->w);
    FILE *f=fopen(path,"rb");assert(f&&fread(&wg,sizeof wg,1,f)==1&&fgetc(f)==EOF&&!fclose(f));
    assert(!memcmp(wg.key,"WGAT7v1",8)&&wg.w==s->w);
    for(int k=0;k<4;k++){
        d[k]=(Cases9){s->n,T7,calloc((size_t)s->n*T7,sizeof(Case9))};assert(d[k].a);
    }
    const double start=omp_get_wtime();
    #pragma omp parallel
    {
        Prefix hist[NUM_HIST];
        for(int k=0;k<NUM_HIST;k++)hist[k]=prefix_new(T7+past9[k]);
        Bank64 file;b64_init(&file);float *lg=malloc(T7*256*4);assert(lg);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s->n;i++){
            const TargetRM *t=s->a+i;read_rm(s,i,lg);
            const uint8_t *x=t->x;
            size_t take=t->pre_len<CAP9?t->pre_len:CAP9;
            b64_reset(&file);b64_feed(&file,x-take,take);Working local={0};
            for(int k=0;k<NUM_HIST;k++){
                int h=take<(size_t)past9[k]?(int)take:past9[k];
                prefix_reset(hist+k);
                for(int j=-h;j<0;j++)prefix_push(hist+k,x[j]);
            }
            double odds=0.,err=0.;
            for(int j=0;j<T7;j++){
                int y=x[j+1];const float *z=lg+j*256;double p[256];
                double b=distribution(z,y,p);
                working_observe(&local,x[j]);
                Match cur=working_query(&local,x+j,j+1,0);
                Match mf=b64_query(&file,x+j,j+1,j+1);
                int check=i<1||j%257==0;
                double live=pred3(&cur,NULL,NULL,1,y,z,p,s->w,wg.coef[W_LIVE12],check,b,&err);
                double pair=pred3(&cur,&mf,NULL,2,y,z,p,s->w,filec,check,b,&err);
                double parent=exp(-guarded_rm(live,pair,&odds));
                size_t ix=(size_t)i*T7+j;
                Offers a;
                for(int k=0;k<NUM_HIST;k++){
                    prefix_push(hist+k,x[j]);prefix_offers(hist+k,&a,FLAT_OFFSET);
                    d[k].a[ix]=case9(&a,y,p[y]);
                }
                d[3].a[ix]=case9(&a,y,parent);
            }
        }
        b64_free(&file);free(lg);
        for(int k=0;k<NUM_HIST;k++)prefix_free(hist+k);
    }
    printf("long sample %s width=%d rows=%d seconds=%.3f\n",s->split,s->w,s->n,omp_get_wtime()-start);
}
int main(int argc,char **argv) {
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc!=3)return 2;
    int w=atoi(argv[1]);assert(w==1024||w==4096);
    const char *part=argv[2];
    int fit=!strcmp(part,"fit");
    PanelRM *s=open_rm(part,w);
    double filec[NF]={0};
    char file[256];snprintf(file,sizeof file,"runs/v9/scores/file26_%d.bin",w);
    if(fit){
        fit_file(s,filec);
        FILE *f=fopen(file,"wb");assert(f&&fwrite(filec,sizeof filec,1,f)==1&&!fclose(f));
    }else{
        FILE *f=fopen(file,"rb");assert(f&&fread(filec,sizeof filec,1,f)==1&&fgetc(f)==EOF&&!fclose(f));
    }
    Cases9 d[4];bank_cases(s,d,filec);
    static const char *modes[]={"live","warm","file","stack"};
    for(int i=0;i<4;i++){
        char root[256],path[320];
        snprintf(root,sizeof root,"runs/v9/scores/long_%d_%s",w,modes[i]);
        snprintf(path,sizeof path,"%s.rates",root);
        Rates r[2];
        if(fit){
            for(int k=0;k<2;k++)r[k]=fit9(d[i],k,0);
            write_rates(path,r,2);
        }
        read_rates(path,r,2);
        evaluate9(d[i],r,r+1,root,part);free(d[i].a);
    }
    free_rm(s);
}

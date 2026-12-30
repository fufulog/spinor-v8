#define HISTORY_LIB7
#include "history.c"
#include "tangent7.h"
static FitT9 data_t7(const char *split,const char *key,int source,int persist){
    double t0=omp_get_wtime();
    Design7 spec=design7(key);assert(!spec.maximum);
    Reader7 r;assert(load_reader7(&r,"runs/v9/model/warm4096.reader"));
    char path[300];snprintf(path,sizeof path,"runs/v9/scores/history_%s_%s.rates",key,base_name7[source]);
    Param9 rates[2];FILE *f=fopen(path,"rb");assert(f&&fread(rates,sizeof rates,1,f)==1&&!fclose(f));
    PanelRM *s=open_rm(split,T7);int n=s->n;
    FitT9 d={.rows=n,.width=T7,.doc=calloc(n,sizeof *d.doc),.penalty=1e-5};assert(d.doc);
    long long total=0;int peak=0;double err=0.;
    #pragma omp parallel reduction(+:total) reduction(max:peak,err)
    {
        float *lg=malloc(T7*256*4);assert(lg);
        Bank64 b;b64_init(&b);ReaderState state={0};ReaderTmp tmp;
        Present7 *c=malloc(sizeof *c);State7 *h=malloc(sizeof *h);Read7 *w=malloc(sizeof *w);
        Dictionary9 *a=malloc(sizeof *a);assert(c&&h&&w&&a);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<n;i++){
            TargetRM tgt=s->a[i];read_rm(s,i,lg);
            int pre=tgt.pre_len<RM_H?tgt.pre_len:RM_H;
            b64_reset(&b);b64_feed(&b,tgt.x-pre,pre);reset_reader7(&state);
            memset(h,0,sizeof *h);
            DocT9 *doc=d.doc+i;doc->point=malloc(T7*sizeof *doc->point);assert(doc->point);
            for(int t=0;t<T7;t++){
                double z[256],q[256],out[256];
                predict_reader7(&r,&state,&b,tgt.x[t],lg+t*256,&tmp,q);
                if(source==VANILLA7)distribution(lg+256*t,0,z);
                const double *p=source==VANILLA7?z:source==FILE7?tmp.base:q;
                find7(&b,&state.live,c);history_read7(w,h,rates+persist,c,spec,p,out);
                dictionary7(a,w,c,spec,p);
                err=fmax(err,check_terms7(a,w,p));
                if(a->n>peak)peak=a->n;
                // All features and the complete distribution exist before y.
                int y=tgt.x[t+1];
                save_terms9(doc,t,a,y,p[y],w->raw[y]);
                history_write7(h,w,y,p[y]);write_reader7(&state,&tmp,y);
            }
            total+=doc->n;
        }
        b64_free(&b);free(c);free(h);free(w);free(lg);free(a);
    }
    printf("grouped %s %s %s carry=%d rows=%d mean=%.5f peak=%d max_identity=%.4g sec=%.3f\n",
           split,key,base_name7[source],persist,n,(double)total/n/T7,peak,err,omp_get_wtime()-t0);
    assert(err<1e-9);free_rm(s);
    return d;
}
int main(int argc,char **argv){
    if(argc<5){
        fprintf(stderr,"tangent7 fit|val|test united|far|older carry|restart raw|file|stack ...\n");return 2;
    }
    setvbuf(stdout,NULL,_IOLBF,0);
    const char *key=argv[2];
    int fit=!strcmp(argv[1],"fit"),persist=!strcmp(argv[3],"carry");
    assert(persist||!strcmp(argv[3],"restart"));
    const char *split=fit?"val":argv[1];
    for(int j=4;j<argc;j++){
        int b=parent_name7(argv[j]);
        char prefix[256],path[300],score[350];
        snprintf(prefix,sizeof prefix,"runs/v9/scores/tangent7_%s_%s_%s",key,argv[3],argv[j]);
        snprintf(path,sizeof path,"%s.weights",prefix);
        snprintf(score,sizeof score,"%s.%s.csv",prefix,split);
        enum {N=4};int dims[N]={1,6,14,TAN9};
        if(fit){
            FitT9 d=data_t7("fit",key,b,persist);
            fit_t9(&d,dims,N,path);release_t9(&d);
        }
        Tangent9 w[N];read_t9(path,w,N);
        FitT9 d=data_t7(split,key,b,persist);
        score_t9(&d,w,N,score);release_t9(&d);
    }
}

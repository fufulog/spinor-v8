// Independent online verification with all 256 emissions and unreduced
// per-step observed likelihoods from the sparse offline graph.
#define HISTORY_LIB7
#include "history.c"
#include "history_stream.h"
static void replay7(const char *split,const char *name,int parent){
    Design7 spec=design7(name);
    char path[330];snprintf(path,sizeof path,"runs/v9/scores/history_%s_%s.rates",name,base_name7[parent]);
    Param9 rates[2];FILE *f=fopen(path,"rb");assert(f&&fread(rates,sizeof rates,1,f)==1&&!fclose(f));
    Reader7 r;assert(load_reader7(&r,"runs/v9/model/warm4096.reader"));
    Panel7 ref=open_history7(split,spec);
    PanelRM *s=open_rm(split,T7);assert(s->n==ref.graph.rows);
    double mass=0,error=0,difference=0,mean=0;
    #pragma omp parallel reduction(max:mass,error,difference) reduction(+:mean)
    {
        float *lg=malloc(T7*256*4);assert(lg);
        Bank64 b;b64_init(&b);ReaderState state={0};ReaderTmp tmp;
        Present7 *c=malloc(sizeof *c);State7 *h=malloc(sizeof *h);Read7 *w=malloc(sizeof *w);assert(c&&h&&w);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s->n;i++){
            TargetRM a=s->a[i];read_rm(s,i,lg);
            int pre=a.pre_len<RM_H?a.pre_len:RM_H;
            b64_reset(&b);b64_feed(&b,a.x-pre,pre);reset_reader7(&state);
            double pred[T7],odds=0.;
            flow9(&ref.graph.example[i],ref.pp[parent]+i*T7,rates+1,NULL,pred,NULL);
            memset(h,0,sizeof *h);
            for(int t=0;t<T7;t++){
                double raw[256],q[256],out[256];
                predict_reader7(&r,&state,&b,a.x[t],lg+t*256,&tmp,q);
                distribution(lg+256*t,0,raw);
                const double *p=parent==VANILLA7?raw:parent==FILE7?tmp.base:q;
                find7(&b,&state.live,c);history_read7(w,h,rates+1,c,spec,p,out);
                double m=0.,g=0.;
                for(int z=0;z<256;z++){
                    assert(out[z]>0.&&w->raw[z]>0.);
                    g+=out[z];m+=w->raw[z];
                }
                mass=fmax(mass,fmax(fabs(m-1.),fabs(g-1.)));
                int y=a.x[t+1];
                assert(p[y]==ref.pp[parent][i*T7+t]);
                double u=agreed(p[y],pred[t],logistic9(odds));
                odds+=log(pred[t]/p[y]);
                error=fmax(error,fmax(fabs(pred[t]-w->raw[y]),fabs(u-out[y])));
                difference=fmax(difference,fabs(log2(out[y]/u)));
                mean-=log2(out[y])/(s->n*T7);
                history_write7(h,w,y,p[y]);write_reader7(&state,&tmp,y);
            }
        }
        b64_free(&b);free(c);free(lg);free(h);free(w);
    }
    printf("history-stream %s %s %s sites=%d bpb=%.9f mass=%.4g error=%.4g maxbit=%.4g payload=%zu "
            "active_max=%zu frame_max=%zu origins_buf=%zu\n",
            split,name,base_name7[parent],s->n*T7,mean,mass,error,difference,
            sizeof(Param9),sizeof(State7),sizeof(Read7),sizeof(Present7));
    assert(error<1e-9&&mass<1e-11&&difference<1e-7);
    free_rm(s);close_history7(&ref);
}
int main(int argc,char **argv){
    assert(argc>=4&&argc%2==0);
    setvbuf(stdout,NULL,_IOLBF,0);
    for(int i=2;i<argc;i+=2)replay7(argv[1],argv[i],parent_name7(argv[i+1]));
}

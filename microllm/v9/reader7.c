#include "reader7.h"
static const char *modelpath="runs/v9/model/warm4096.reader";
static void pack7(void){
    Reader7 r;
    FILE *f=fopen("runs/v8/working/warm_gates.4096.bin","rb");
    WarmGates w;assert(f&&fread(&w,sizeof w,1,f)==1 && w.w==4096 && !fclose(f));
    memcpy(r.live,w.coef[W_LIVE12],sizeof r.live);
    f=fopen("runs/v9/scores/file26_4096.bin","rb");assert(f&&fread(&r.file,sizeof r.file,1,f)==1&&!fclose(f));
    f=fopen("runs/v9/scores/long_4096_stack.rates","rb");
    assert(f&&!fseek(f,sizeof(Rates),SEEK_SET)&&fread(&r.rates,sizeof r.rates,1,f)==1&&!fclose(f));
    assert(valid_reader7(&r));
    f=fopen(modelpath,"wb");assert(f&&fwrite(&r,sizeof r,1,f)==1&&!fclose(f));
    Reader7 s;assert(load_reader7(&s,modelpath)&&!memcmp(&s,&r,sizeof r));
}
int main(int argc,char **argv){
    if(argc<2)return 2;
    if(!strcmp(argv[1],"pack")){pack7();return 0;}
    Reader7 r;assert(load_reader7(&r,modelpath));
    PanelRM *s=open_rm(argv[1],4096);
    double *out=calloc(s->n,sizeof(double));assert(out);
    double err=0,mean=0,time=0;
    #pragma omp parallel reduction(max:err) reduction(+:time)
    {
        float *lg=malloc(T7*256*4);assert(lg);
        Bank64 b;b64_init(&b);
        ReaderState state={0};ReaderTmp tmp;
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<s->n;i++){
            TargetRM a=s->a[i];
            read_rm(s,i,lg);
            int pre=a.pre_len<RM_H?a.pre_len:RM_H;
            double t0=omp_get_wtime();
            b64_reset(&b);b64_feed(&b,a.x-pre,pre);reset_reader7(&state);
            for(int j=0;j<T7;j++){
                double q[256],mass=0.;
                predict_reader7(&r,&state,&b,a.x[j],lg+256*j,&tmp,q);
                for(int y=0;y<256;y++){assert(q[y]>0.);mass+=q[y];}
                err=fmax(err,fabs(mass-1.));
                int y=a.x[j+1];out[i]-=log2(q[y])/T7;
                write_reader7(&state,&tmp,y);
            }
            time+=omp_get_wtime()-t0;
        }
        b64_free(&b);free(lg);
    }
    assert(err<1e-11);
    char path[512];snprintf(path,sizeof path,"runs/v9/scores/long_4096_stack.%s.csv",argv[1]);
    FILE *f=fopen(path,"rb");char line[650];assert(f&&fgets(line,sizeof line,f));
    double delta=0;
    for(int i=0;i<s->n;i++){
        assert(fgets(line,sizeof line,f));int k;double v;
        assert(sscanf(line,"%d,%*f,%*f,%*f,%*f,%lf",&k,&v)==2&&k==i);
        delta=fmax(delta,fabs(v-out[i]));mean+=out[i]/s->n;
    }
    assert(!fclose(f)&&delta<1e-9);
    printf("reader7 %s n=%d rows=%d bpb=%.9f max_file_delta=%.3g mass_error=%.3g "
           "payload=%zu live=%zu file=%zu scratch=%zu threads=%d cpu_us_site=%.4f\n",
           argv[1],s->n*T7,s->n,mean,delta,err,sizeof r,sizeof(ReaderState),
           sizeof(Bank64)+3*RM_H+4*RM_IDX,sizeof(ReaderTmp),omp_get_max_threads(),time*1.e6/(s->n*T7));
    free_rm(s);free(out);
}

// 128-label reset-window panel. One neural traversal, regardless of routing.
#include "parent.h"
#include "bridge_fit.h"
#define COMPARE9_LIB
#include "compare.c"
#include <sys/stat.h>
static void save_parent9(Parent9 spec,const char *split,const char *pm){
    char path[360],tmp[400];
    snprintf(path,sizeof path,"runs/v9/panel/%s.%s.prob",spec.id,split);
    snprintf(tmp,sizeof tmp,"%s.tmp.%d",path,getpid());
    Spans9 d=data9(split);
    size_t n=(size_t)d.n*FM_D;
    struct stat st;
    if(!stat(path,&st)){
        assert((size_t)st.st_size==n*sizeof(P9) && !access(spec.readout,R_OK));
        free(d.raw);printf("existing %s\n",path);return;
    }
    int fit=!strcmp(split,"cal")&&access(spec.readout,R_OK);
    Engine85 base;
    open9(&base,&spec,!fit);
    P9 *p=malloc(n*sizeof *p);
    float *logits=fit?malloc(n*256*sizeof(float)):NULL;
    assert(p&&(!fit||logits));
    double t=omp_get_wtime();
    #pragma omp parallel
    {
        Engine85 e=base;
        e.s=new_vstream(&e.core);
        #pragma omp for schedule(dynamic,4)
        for(int j=0;j<d.n;j++){
            const uint8_t *x=d.x+(size_t)j*129;
            reset_e85(&e);
            for(int i=0;i<FM_D;i++){
                float z[256];double a[256];
                int y=x[i+1];size_t k=(size_t)j*FM_D+i;
                raw9(&e,spec.mean,x[i],z);distribution(z,y,a);
                p[k].plain=a[y];
                if(fit)memcpy(logits+k*256,z,sizeof z);
                else {readout(base.c,e.s->history,z,0);distribution(z,y,a);p[k].full=a[y];}
            }
        }
        free_vstream(e.s);
    }
    printf("neural %s %s %.3f s\n",spec.id,split,omp_get_wtime()-t);
    if(fit){
        assert(pm && !strncmp(spec.readout,"runs/v9/",8));
        Program *pr=pload(pm);
        Lift a=lift(pr);
        Panel panel={FM_D,d.n,d.x,logits};
        Bridges b=fit_bridges(panel,&a);
        char name[256];snprintf(name,sizeof name,"runs/v9/model/%s",spec.id);
        write_bridges(name,&b,&a);
        base.c=load_compiled(spec.readout);
        #pragma omp parallel for schedule(static)
        for(int j=0;j<d.n;j++){
            const uint8_t *x=d.x+(size_t)j*129;
            uint64_t h=0;
            for(int i=0;i<FM_D;i++){
                size_t k=(size_t)j*FM_D+i;int y=x[i+1];
                float *z=logits+k*256;double w[256];
                h=push8(h,x[i]);readout(base.c,h,z,0);distribution(z,y,w);p[k].full=w[y];
            }
        }
        free(pr);free(a.inc);free(logits);
    }
    close_e85(&base);
    double l1=0,l2=0;
    for(size_t j=0;j<n;j++){
        assert(p[j].plain>0&&p[j].full>0);l1-=log2(p[j].plain);l2-=log2(p[j].full);
    }
    FILE *f=fopen(tmp,"wbx");assert(f&&fwrite(p,sizeof *p,n,f)==n&&!fclose(f));
    assert(!rename(tmp,path));free(p);free(d.raw);
    printf("panel %s %s labels=%zu core=%.9f pack=%.9f elapsed=%.3f\n",
           spec.id,split,n,l1/n,l2/n,omp_get_wtime()-t);
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc<4){
        fputs("measure 16000|128000 fit|SPLIT ID ...\n",stderr);return 2;
    }
    int n=atoi(argv[1]);assert(n==16000||n==128000);
    const char *pm=n==16000?"runs/v8/memory/f2.64.pm":"runs/v9/model/expanded.pm";
    for(int j=3;j<argc;j++){
        Parent9 p=identify9(argv[j]);
        if(!strcmp(argv[2],"fit")){
            save_parent9(p,"cal",pm);save_parent9(p,"val",NULL);
        }else save_parent9(p,argv[2],NULL);
    }
    return 0;
}

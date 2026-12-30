// Cache unmodified V7-4K readouts once. Independent, strictly causal streams.
// One file per span so future CPU runs can resume after an interruption.
#include "../v7/spinor_cpu.h"
#include "windows.h"
#include <errno.h>
#include <omp.h>
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
enum { HORIZON=4096, NLOG=HORIZON*CVOC };
static CModel backbone;
static uint8_t *read_pack(const char *path,size_t *len){
    FILE *f=fopen(path,"rb");assert(f&&!fseek(f,0,SEEK_END));
    *len=ftell(f);rewind(f);uint8_t *d=malloc(*len);assert(d&&fread(d,1,*len,f)==*len);
    fclose(f);return d;
}
static void process(const char* dir,const char* split,int w){
    char path[512];size_t len;
    snprintf(path,sizeof path,"data/blood_%s.bin",split);
    uint8_t *b=read_pack(path,&len);
    Document* doc;int nd=documents(b,len,&doc,0),ns=0;
    Slice *sel=calloc(nd,sizeof *sel);assert(sel);
    for(int i=0;i<nd;i++){
        size_t start=doc[i].body+128;
        if(doc[i].end>=start+HORIZON+1){
            size_t off=start+(doc[i].end-start-HORIZON-1)/2;
            sel[ns++]=(Slice){i,0,off};
        }
    }
    assert(ns>0);
    double t0=omp_get_wtime();
    printf("V7 split=%s W=%d streams=%d labels=%d threads=%d\n",split,w,ns,ns*HORIZON,omp_get_max_threads());
    int completed=0,computed=0;
    #pragma omp parallel
    {
        CState *s=calloc(1,sizeof *s);assert(s);cstate_init(s,w);
        float *lg=malloc(NLOG*sizeof *lg);assert(lg);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<ns;i++){
            char dst[512],tmp[544];
            snprintf(dst,sizeof dst,"%s/%s.%d.%04d.f32",dir,split,w,sel[i].id);
            struct stat st;
            if(!stat(dst,&st)){assert(st.st_size==NLOG*sizeof(float));continue;}
            assert(errno==ENOENT);
            const uint8_t *x=b+sel[i].offset;
            cstate_reset(s,&backbone,1);
            for(int t=0;t<HORIZON;t++)c_step(&backbone,s,x[t],lg+t*CVOC);
            assert(s->pos==HORIZON);
            for(int k=0;k<NLOG;k++)assert(isfinite(lg[k]));
            snprintf(tmp,sizeof tmp,"%s.tmp.%ld",dst,(long)getpid());
            FILE *out=fopen(tmp,"wbx");assert(out&&fwrite(lg,sizeof *lg,NLOG,out)==NLOG);
            assert(!fclose(out)&&!rename(tmp,dst));
            #pragma omp critical
            {
                ++computed;
                if(!(++completed%16))printf("  %s W=%d finished %d new, %.2f s\n",split,w,completed,omp_get_wtime()-t0);
            }
        }
        cstate_free(s);free(s);free(lg);
    }
    snprintf(path,sizeof path,"%s/%s.%d.csv",dir,split,w);
    FILE *idx=fopen(path,"w");assert(idx);
    fputs("file,offset,n\n",idx);
    for(int i=0;i<ns;i++)fprintf(idx,"%d,%zu,%d\n",sel[i].id,sel[i].offset,HORIZON);
    assert(!fclose(idx));
    double sec=omp_get_wtime()-t0;
    printf("  %s W=%d wrote %d reused %d time %.3f s batch %.1f labels/s\n",split,w,computed,ns-computed,sec,computed*HORIZON/sec);
    free(sel);free(doc);free(b);
}
int main(int argc,char**argv){
    if(argc!=4 || (strcmp("val",argv[2])&&strcmp("test",argv[2])))return 1;
    setvbuf(stdout,NULL,_IOLBF,0);int w=atoi(argv[3]);assert(w==1024||w==4096);
    cmodel_load(&backbone,"ckpts/blood_v7_6l_4k.bin");
    process(argv[1],argv[2],w);
    cmodel_free(&backbone);
}

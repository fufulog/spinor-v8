// Exact next-byte probabilities from the original V8.5 streaming engine.
// Preserve only observed probabilities. The memory never reads future rows.
#include "vstream.h"
#define main original_v85_main
#include "v85_decode.c"
#undef main
#include <omp.h>
#include <sys/stat.h>
typedef struct {double plain, full;} PairProb;
static void extract(int seed,const char *split,const uint8_t *x,int n,int width) {
    char ckpt[256],pack[256],out[512],tmp[550];
    snprintf(ckpt,sizeof ckpt,"r8bus_spin4_kr_%d",seed);
    snprintf(pack,sizeof pack,"runs/v8/bridge/r8bus_spin4_kr_%d_0_0.read8",seed);
    Variant85 choice={"v85",ckpt,pack,1};
    snprintf(out,sizeof out,"runs/v9/panel/v85_%d.%s.prob",seed,split);
    snprintf(tmp,sizeof tmp,"%s.tmp.%d",out,getpid());
    struct stat st;
    if(!stat(out,&st)){
        assert((size_t)st.st_size==(size_t)n*width*sizeof(PairProb));
        printf("using %s\n",out); return;
    }
    PairProb *p=calloc((size_t)n*width,sizeof *p);assert(p);
    Engine85 shared;assert(open_e85(&shared,&choice));
    double start=now_s();
    #pragma omp parallel
    {
        Engine85 e=shared;
        e.s=new_vstream(&e.core);
        #pragma omp for schedule(dynamic,4)
        for(int j=0;j<n;j++){
            reset_e85(&e);
            const uint8_t *s=x+(size_t)j*(width+1);
            for(int i=0;i<width;i++){
                float z[256];double probs[256];
                v_step(&e.core,e.s,s[i],z);
                spin4_step(e.s4,&e.s4st,s[i],z);
                int y=s[i+1];
                distribution(z,y,probs);
                double u=probs[y];readout(e.c,e.s->history,z,0); distribution(z,y,probs);
                assert(u>0 && probs[y]>0);
                p[(size_t)j*width+i]=(PairProb){u,probs[y]};
            }
        }
        free_vstream(e.s);
    }
    close_e85(&shared);
    size_t N=(size_t)n*width;
    double l=0,a=0;
    for(size_t i=0;i<N;i++){l-=log2(p[i].plain);a-=log2(p[i].full);}
    FILE *f=fopen(tmp,"wbx");
    assert(f&&fwrite(p,sizeof *p,N,f)==N&&!fclose(f));
    assert(!rename(tmp,out));
    printf("v85 %d %s n=%zu plain=%.9f full=%.9f seconds=%.3f\n",seed,split,N,l/N,a/N,now_s()-start);
    free(p);
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc<2)return 2;
    for(int j=1;j<argc;j++){
        const char *s=argv[j];
        char path[512];
        if(!strcmp(s,"val")||!strcmp(s,"test")||!strcmp(s,"cal"))
            snprintf(path,sizeof path,"runs/v8/data/%s.bin",!strcmp(s,"cal")?"train":s);
        else snprintf(path,sizeof path,"runs/v9/%s.bin",s);
        size_t len;uint8_t *data=load_file(path,&len);
        assert(len%STRIDE==0); int n=len/STRIDE;
        int off=0;if(!strcmp(s,"cal")){assert(n==18000);off=16000;n=2000;}
        for(int i=0;i<2;i++)extract(i?137:42,s,data+(size_t)off*STRIDE,n,STRIDE-1);
        free(data);
    }
}

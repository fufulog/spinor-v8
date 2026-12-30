// Joint learning through the complete latent daughter, or a fixed convex
// combination of the conditional and ordinary negative log-likelihoods.
#include "cross_fit.h"
#include "cross_verify.h"
static void load_cross9(void){
    for(int k=0;k<2;k++){
        char path[200];snprintf(path,sizeof path,"runs/v9/model/half%d.fm",k);
        assert(fm_load(half9+k,path)&&half9[k].rows==64000);
    }
    FILE *f=fopen("runs/v9/model/all_128000_bare_norm_31337.ctl","rb");assert(f);
    assert(fread(&teacher9,sizeof teacher9,1,f)==1 && fgetc(f)==EOF && !fclose(f));
}
static void validate_cross9(const uint8_t *tr){
    // Verify both archive contents by independently walking every LF edge.
    #pragma omp parallel for schedule(static)
    for(int j=0;j<128000;j++){
        const uint8_t *x=tr+(size_t)j*129;
        int self=j/64000;assert(bank_for9(x)==1-self);
        const Index9 *a=half9+self;uint32_t off=j%64000;
        for(int i=0;i<129;i++){
            uint8_t c=a->b[off];
            assert((!c)==(i==128));
            if(c){assert(c==x[i]);off=a->c[c]+rank9(a,off,c);}
            else assert(a->tail[rank9(a,off,0)]==x[i]);
        }
    }
    puts("cross-fold banks exact 128000 rows of 129. No own archive.");
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc!=5 && argc!=2){
        fputs("cross verify | cross norm|mean SEED 0|25|50|100 NEW_PREFIX\n",stderr);return 2;
    }
    size_t size;
    uint8_t *tr=load_file("runs/v9/expanded.bin",&size);assert(size==128000*129);
    SModel m=make_smodel("r8bus_spin4_kr");
    training_start9=tr;load_cross9();
    if(argc==2){
        assert(!strcmp(argv[1],"verify"));
        validate_cross9(tr);verify_fold9=1;law=NORMALIZED;
        for(int k=0;k<2;k++){
            coupling9=k?.5:1.;
            verify_smodel(&m,tr);verify_backbone(&m,tr);
        }
    }else {
        select_law(argv[1]);int seed=atoi(argv[2]),weight=atoi(argv[3]);
        assert((weight==0 || weight==25 || weight==50||weight==100)&&seed>0);
        const char *prefix=argv[4];char path[512];assert(strlen(prefix)<450);
        snprintf(path,sizeof path,"%s.f32",prefix);assert(access(path,F_OK));
        snprintf(path,sizeof path,"%s.f16",prefix);assert(access(path,F_OK));
        coupling9=weight*.01;
        printf("training seed=%d law=%s cross=%d threads=%d\n",seed,argv[1],weight,omp_get_max_threads());
        float *p=calloc(m.np,4);assert(p);
        train9(&m,p,seed,tr,128000);save9(prefix,p,m.np);
        coupling9=0.;int n=0;
        uint8_t *x=load_spans("val",&n);
        snprintf(path,sizeof path,"%s.val.csv",prefix);
        double bpb=score_split(&m,p,"val",x,n,path);
        printf("standalone validation %s seed=%d n=%d bpb=%.9f\n",argv[1],seed,n,bpb);
        free(x);free(p);
    }
    fm_free(half9);fm_free(half9+1);free(tr);
}

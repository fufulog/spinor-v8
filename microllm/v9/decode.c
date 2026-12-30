// Live FP16-storage V8.5 with optional posterior and sequence guard.
#include "vstream.h"
#define main original_v85_main
#include "v85_decode.c"
#undef main
#include <omp.h>
#include "ring.h"

typedef struct {Engine85 e;Rates r;Cursor9 s;} Live9;
typedef struct {double p[256],q[256];Offers a;Prediction9 pred;} Output9;
static void load9_live(Live9 *l,int seed){
    char model[130],bridge[220],path[220];
    snprintf(model,sizeof model,"r8bus_spin4_kr_%d",seed);
    snprintf(bridge,sizeof bridge,"runs/v8/bridge/r8bus_spin4_kr_%d_0_0.read8",seed);
    Variant85 v={"v85",model,bridge,1};assert(open_e85(&l->e,&v));
    snprintf(path,sizeof path,"runs/v9/model/v85_%d.cursor",seed);
    FILE *f=fopen(path,"rb");assert(f&&fread(&l->r,sizeof l->r,1,f)==1&&fgetc(f)==EOF&&!fclose(f));
    for(int i=0;i<FRESH9;i++)assert(l->r.h[i]>0 && l->r.h[i]<1);
    for(int i=0;i<HOLD9;i++)assert(l->r.r[i]>0 && l->r.r[i]<1);
}
static inline void begin9(Live9 *l){reset_e85(&l->e);l->s=(Cursor9){0};}
static inline void predict9(Live9 *l,Output9 *o,uint8_t x,int guard){
    float z[256];decode85(&l->e,x,z);distribution(z,0,o->p);
    ring_offers(&o->a,l->e.s->seen,VT,l->e.s->pos);
    o->pred=read9(&l->s,&l->r,&o->a);
    for(int k=0;k<256;k++)o->q[k]=byteprob9(o->pred,&o->a,k,o->p[k],guard);
}
static inline void commit9(Live9 *l,const Output9 *o,int y){
    observe9(&l->s,o->pred,&o->a,y,o->p[y]);
}
static void check9(int seed,const char *split){
    int n;uint8_t *data=spans(split,&n);
    char path[320];
    snprintf(path,sizeof path,"runs/v9/scores/local_pack_all_%d.%s.csv",seed,split);
    FILE *f=fopen(path,"r");char buf[400];assert(f&&fgets(buf,sizeof buf,f));
    double *ref=calloc(n*3,sizeof(double));assert(ref);
    for(int i=0;i<n;i++){
        int j;double *b=ref+i*3;
        assert(fgets(buf,sizeof buf,f)&&sscanf(buf,"%d,%lf,%*f,%*f,%lf,%lf",&j,b,b+1,b+2)==4&&i==j);
    }
    assert(!fclose(f));
    double err=0,merr=0,total=0.;
    #pragma omp parallel reduction(max:err,merr) reduction(+:total)
    {
        Live9 l;load9_live(&l,seed);
        #pragma omp for schedule(dynamic,2)
        for(int i=0;i<n;i++){
            const uint8_t *x=data+(size_t)i*STRIDE;
            begin9(&l);double row[3]={0};
            for(int j=0;j<VT;j++){
                Output9 o;predict9(&l,&o,x[j],1);
                double mass=0;for(int k=0;k<256;k++)mass+=o.q[k];
                merr=fmax(merr,fabs(mass-1.));
                int y=x[j+1];
                row[0]-=log2(o.p[y])/VT;
                row[1]-=log2(byteprob9(o.pred,&o.a,y,o.p[y],0))/VT;
                row[2]-=log2(o.q[y])/VT;commit9(&l,&o,y);
            }
            total+=row[2];
            for(int j=0;j<3;j++)err=fmax(err,fabs(row[j]-ref[i*3+j]));
        }
        close_e85(&l.e);
    }
    printf("verify seed=%d split=%s labels=%d guard=%.9f max_bpb_err=%.3g max_mass_err=%.3g\n",
       seed,split,n*VT,total/n,err,merr);
    assert(err<1e-8 && merr<1e-12);free(data);free(ref);
}
static void check_roll(void){
    uint8_t x[4096];Rng rng={1234};
    for(int k=0;k<5;k++){
        for(int i=0;i<4096;i++) x[i]=rng_u64(&rng)%(1u<<(2*k));
        Prefix h=prefix_new(VT);
        uint8_t ring[VT]={0};
        for(int t=0;t<4096;t++){
            ring[t%VT]=x[t];Offers a,b;ring_offers(&a,ring,VT,t+1);
            prefix_reset(&h);
            int first=t+1<VT?0:t+1-VT;
            for(int j=first;j<=t;j++)prefix_push(&h,x[j]);
            prefix_offers(&h,&b,FLAT_OFFSET);
            if(t+1>=VT && b.length && !memcmp(x+first,x+t+1-b.length,b.length))
                b.extend[x[first+b.length]]--;
            assert(a.length==b.length&&a.count==b.count&&a.winner==b.winner);
            assert(!memcmp(a.w,b.w,sizeof a.w)&&!memcmp(a.extend,b.extend,sizeof a.extend));
        }
        prefix_free(&h);
    }
    puts("ring parity 20480 positions including full-window expiry");
}
static inline int draw9(const double *p,int cat,Rng *rng){
    if(!cat){int y=0;for(int j=1;j<256;j++)if(p[j]>p[y])y=j;return y;}
    double u=(rng_u64(rng)>>11)*0x1p-53;
    int k=0;for(;k<255;k++){u-=p[k];if(u<0)break;} return k;
}
static double rollout9(Live9 *l,const uint8_t *prefix,uint8_t *bytes,int n,int cat,int extra,uint64_t seed){
    Output9 o;float z[256];begin9(l);
    for(int j=0;j<VT-1;j++){
        if(extra){predict9(l,&o,prefix[j],1);commit9(l,&o,prefix[j+1]);}
        else decode85(&l->e,prefix[j],z);
    }
    uint8_t tok=prefix[VT-1];Rng rng={seed};
    double start=now_s();
    for(int i=0;i<n;i++){
        if(extra){
            predict9(l,&o,tok,1);tok=draw9(o.q,cat,&rng);commit9(l,&o,tok);
        }else{
            decode85(&l->e,tok,z);
            if(!cat)tok=choose8(z);
            else{distribution(z,0,o.p);tok=draw9(o.p,1,&rng);}
        }
        bytes[i]=tok;
    }
    return now_s()-start;
}
static void bench9(int n,int rounds){
    int rows;uint8_t *x=spans("val",&rows);
    uint8_t *bytes=malloc(n>512?n:512);assert(bytes);
    Live9 l;load9_live(&l,42);
    puts("case,mode,round,bytes,seconds,bytes_per_sec,distinct,state,checkpoint,reader,scratch");
    for(int r=0;r<rounds;r++)for(int u=0;u<4;u++){
        int k=(r+u)%4;
        int extra=k&1,cat=k>>1;
        const uint8_t *p=x+((37+97*r)%rows)*STRIDE;
        rollout9(&l,p,bytes,512,cat,extra,1337);
        double sec=rollout9(&l,p,bytes,n,cat,extra,1337+r);
        int seen[256]={0},distinct=0;
        for(int j=0;j<n;j++){distinct+=!seen[bytes[j]];seen[bytes[j]]=1;}
        printf("%s,%s,%d,%d,%.9f,%.3f,%d,%zu,%zu,%zu,%zu\n",extra?"v85_live":"v85",
            cat?"categorical":"greedy",r,n,sec,n/sec,distinct,
            state_bytes(&l.e)+extra*sizeof(Cursor9),l.e.ckpt_bytes,psize(l.e.c->buckets)+extra*sizeof(Rates),
            extra?sizeof(Output9):cat?sizeof(double)*256:0);
    }
    free(bytes);free(x);close_e85(&l.e);
}
static int sample9(int seed,int n,int cat){
    // Read a binary prefix and emit exactly n bytes to stdout. No shell or
    // code execution. The last input is consumed in the first decode step.
    Live9 l;load9_live(&l,seed);begin9(&l);
    int x=fgetc(stdin);if(x==EOF){close_e85(&l.e);return 2;}
    Output9 o;
    for(int y;(y=fgetc(stdin))!=EOF;x=y){
        predict9(&l,&o,x,1);commit9(&l,&o,y);
    }
    if(ferror(stdin)){close_e85(&l.e);return 2;}
    Rng rng={1337};
    for(int i=0;i<n;i++){
        predict9(&l,&o,x,1);x=draw9(o.q,cat,&rng);commit9(&l,&o,x);
        if(fputc(x,stdout)==EOF){close_e85(&l.e);return 1;}
    }
    close_e85(&l.e);return fflush(stdout)!=0;
}
int main(int argc,char **argv){
    if(argc==2&&!strcmp(argv[1],"pack")){
        for(int s=0;s<2;s++){
            int seed=s?137:42;char path[256];
            snprintf(path,sizeof path,"runs/v9/scores/local_pack_all_%d.rates",seed);
            Rates r;FILE *f=fopen(path,"rb");assert(f&&!fseek(f,sizeof r,SEEK_SET)&&fread(&r,sizeof r,1,f)==1&&!fclose(f));
            snprintf(path,sizeof path,"runs/v9/model/v85_%d.cursor",seed);
            f=fopen(path,"wb");assert(f&&fwrite(&r,sizeof r,1,f)==1&&!fclose(f));
        }
        return 0;
    }
    if(argc==3&&!strcmp(argv[1],"check")){
        check_roll();check9(42,argv[2]);check9(137,argv[2]);return 0;
    }
    if(argc==4&&!strcmp(argv[1],"bench")&&atoi(argv[2])>0&&atoi(argv[3])>0){
        bench9(atoi(argv[2]),atoi(argv[3]));return 0;
    }
    if(argc==5&&!strcmp(argv[1],"sample")&&atoi(argv[3])>0&&
       (!strcmp(argv[4],"greedy")||!strcmp(argv[4],"cat")))
        return sample9(atoi(argv[2]),atoi(argv[3]),!strcmp(argv[4],"cat"));
    fputs("decode pack | check val | bench N R | sample {42|137} N {greedy|cat} <prefix >continuation\n",stderr);
    return 2;
}

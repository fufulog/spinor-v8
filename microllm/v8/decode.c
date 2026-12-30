// Local decoder. A token in these experiments is exactly one byte.
#include "stream.h"
#include <errno.h>
#include <sched.h>
#include <sys/stat.h>
enum { GREEDY=0, CATEGORICAL=1, GUARDED=2 };
static const char *mode_name[]={"greedy","categorical","guarded"};
typedef struct { const char *name,*family,*weights,*reader; int pm; } Case;
#define TRAIN8 "runs/v8/train/"
static const Case cases[]={
    {"small","small",TRAIN8 "small_42_0_0.f16",NULL,0},
    {"small_read64","small",TRAIN8 "small_42_0_0.f16","runs/v8/bridge/small_42_0_0.read8",0},
    {"small_read215","small",TRAIN8 "small_42_0_0.f16","runs/v8/equal/small_42_215_100.read8",0},
    {"small_joint64","small",TRAIN8 "small_42_64_100.f16","runs/v8/memory/f2.64.pm",1},
    {"small_swap","small",TRAIN8 "small_42_64_100.f16","runs/v8/memory/f2.215.pm",1},
    {"small_joint215","small",TRAIN8 "small_42_215_100.f16","runs/v8/memory/f2.215.pm",1},
    {"wide","wide",TRAIN8 "wide_42_0_0.f16",NULL,0},
    {"wide_read64","wide",TRAIN8 "wide_42_0_0.f16","runs/v8/bridge/wide_42_0_0.read8",0}
};
#define NCASE (int)(sizeof(cases)/sizeof(*cases))
static float *read_half(const Model *m,const char *path){
    float *p=malloc(m->np*4);FILE *f=fopen(path,"rb");
    if(!p||!f){perror(path);exit(1);}
    for(size_t i=0;i<m->np;i++){
        _Float16 val;if(fread(&val,2,1,f)!=1||!isfinite((float)val))exit(1);
        p[i]=(float)val;
    }
    if(fgetc(f)!=EOF||fclose(f))exit(1);
    return p;
}
static AExpert load_expert(const Case *c){
    AExpert e={0};
    if(c->reader&&c->pm)e.pm=pload(c->reader);
    if(c->reader&&!c->pm)e.read=load_compiled(c->reader);
    return e;
}
static void close_expert(AExpert *e){free((void*)e->pm);free((void*)e->read);}
static int argmax8(const float *z){
    int v=0;
    for(int i=1;i<256;i++)if(z[i]>z[v])v=i;
    return v;
}
static uint8_t next_byte(const ACore *a,AStream *s,AExpert *e,float z[256],int mode,Rng *rng){
    double p[256],p0[256];
    if(mode==GUARDED)distribution(z,0,p0);
    inject_a(a,s,e,z);
    if(mode==GREEDY)return argmax8(z);
    distribution(z,0,p);
    double u=(rng_u64(rng)>>11)*0x1p-53;
    if(mode==GUARDED){
        double w=exp(-softp8(-e->odds));
        for(int v=0;v<256;v++){
            u-=w*p[v]+(1-w)*p0[v];
            if(u<0||v==255){e->odds+=log(p[v])-log(p0[v]);return v;}
        }
    }else for(int v=0;v<256;v++){u-=p[v];if(u<0)return v;}
    return 255;
}
static double generate(const ACore *a,AStream *s,AExpert *e,const uint8_t *prefix,int context,
                       uint8_t *out,int length,int mode,uint64_t seed){
    assert(context>0&&length>0);
    Rng state={seed};float z[256];
    stream_reset(s);e->odds=0;
    for(int j=0;j<context-1;j++)stream_step(a,s,prefix[j],z);
    uint8_t input=prefix[context-1];
    double t0=now_s();
    for(int j=0;j<length;j++){
        stream_step(a,s,input,z);
        input=next_byte(a,s,e,z,mode,&state);
        out[j]=input;
    }
    return now_s()-t0;
}
static void verify_case(const Case *c){
    Model m=config(c->family);float *p=read_half(&m,c->weights);
    ACore a;core_init(&a,&m,p);AStream s;stream_init(&s,&a);
    AExpert e=load_expert(c);
    int n;uint8_t *x=spans("val",&n);Workspace w;
    float *truth=malloc(LENGTH*256*4);assert(truth);
    double max_abs=0,observed=0,expected=0;
    int match=0,steps=0;
    for(int r=0;r<32;r++){
        const uint8_t *q=x+(n*r/32)*STRIDE;
        stream_reset(&s);run_one(&m,p,NULL,&w,q,NULL,truth);
        uint64_t h=0;
        for(int t=0;t<LENGTH;t++){
            float z[256];stream_step(&a,&s,q[t],z);h=push8(h,q[t]);
            assert(s.history==h&&s.pos==(uint64_t)t+1);
            float *gold=truth+t*256;
            for(int k=0;k<256;k++)max_abs=fmax(max_abs,fabs(z[k]-gold[k]));
            inject_a(&a,&s,&e,z);
            if(e.read)readout(e.read,h,gold,0);
            if(e.pm){Correction inc;pread8(e.pm,h,&inc);papply(&inc,gold,p[m.gate],0);}
            for(int k=0;k<256;k++)max_abs=fmax(max_abs,fabs(z[k]-gold[k]));
            match+=argmax8(gold)==argmax8(z);steps++;
            double pr[256];int y=q[t+1];
            expected+=distribution(gold,y,pr);observed+=distribution(z,y,pr);
        }
    }
    assert(max_abs<.001&&fabs(expected-observed)/steps<1e-5&&match>=steps-2);
    // Cycling the KV ring cannot feed an expert's output back into the core.
    // Reuse the cleared state with different readers on an identical trajectory.
    uint8_t *other=malloc(1024);
    assert(other);
    for(int mode=0;mode<=2;mode++){
        uint8_t alt[1024];
        generate(&a,&s,&e,x,128,other,1024,mode,6507);
        generate(&a,&s,&e,x,128,alt,1024,mode,6507);
        assert(!memcmp(other,alt,1024));
    }
    printf("verify %-16s max_logit=%.3g bpb_abs=%.3g top1=%d/%d kv=%zu\n",
           c->name,max_abs,fabs(expected-observed)/(M_LN2*steps),match,steps,a_kv_bytes(&a));
    free(other);free(truth);free(x);free(p);free(a.p);free(s.kv);close_expert(&e);
}
static void bench(int length,int repeats){
    int n;uint8_t *x=spans("val",&n);uint8_t *out=malloc(length>512?length:512);assert(out);
    puts("case,mode,round,bytes,seconds,bytes_per_sec,distinct,stream_id,kv_bytes,checkpoint_bytes,memory_bytes");
    for(int r=0;r<repeats;r++)for(int idx=0;idx<NCASE;idx++){
        const Case *c=cases+(idx+3*r)%NCASE;
        Model m=config(c->family);float *p=read_half(&m,c->weights);
        ACore a;core_init(&a,&m,p);AStream s;stream_init(&s,&a);AExpert e=load_expert(c);
        const uint8_t *prefix=x+((37+97*r)%n)*STRIDE;
        size_t memory=e.read?psize(e.read->buckets):e.pm?psize(e.pm->buckets):0;
        for(int j=0;j<(memory?3:2);j++){
            int mode=(j+r)%(memory?3:2);
            generate(&a,&s,&e,prefix,128,out,512,mode,1337);
            double sec=generate(&a,&s,&e,prefix,128,out,length,mode,1337+r);
            unsigned char seen[256]={0};int distinct=0;uint64_t state=1;
            for(int i=0;i<length;i++){distinct+=!seen[out[i]];seen[out[i]]=1;state=pmix(state+out[i]);}
            printf("%s,%s,%d,%d,%.8f,%.3f,%d,%016llx,%zu,%zu,%zu\n",c->name,mode_name[mode],
                r,length,sec,length/sec,distinct,(unsigned long long)state,a_kv_bytes(&a),m.np*2,memory);
        }
        free(p);free(a.p);free(s.kv);close_expert(&e);
    }
    free(x);free(out);
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc==2&&!strcmp(argv[1],"check")){
        for(int j=0;j<NCASE;j++)verify_case(cases+j);
        return 0;
    }
    if(argc==4&&!strcmp(argv[1],"bench")){
        int length=atoi(argv[2]),repeats=atoi(argv[3]);assert(length>0&&length<1000000&&repeats>0&&repeats<=50);
        bench(length,repeats);return 0;
    }
    if(argc==9&&!strcmp(argv[1],"run")){
        Model m=config(argv[2]);float *p=read_half(&m,argv[3]);
        ACore a;core_init(&a,&m,p);AStream s;stream_init(&s,&a);
        size_t len=strlen(argv[4]);
        int pm=len>3&&!strcmp(argv[4]+len-3,".pm");
        Case spec={"custom",argv[2],argv[3],strcmp(argv[4],"-")?argv[4]:NULL,pm};
        AExpert e=load_expert(&spec);
        int mode=-1;for(int i=0;i<3;i++)if(!strcmp(argv[5],mode_name[i]))mode=i;
        int count=atoi(argv[6]);assert(mode>=0&&count>=1&&count<=1000000);
        size_t bytes;uint8_t *prefix=load_file(argv[7],&bytes),*out=malloc(count);assert(bytes&&bytes<=1000000&&out);
        double sec=generate(&a,&s,&e,prefix,(int)bytes,out,count,mode,1337);
        FILE *f=fopen(argv[8],"wbx");if(!f){perror(argv[8]);return 1;}
        assert(fwrite(out,1,count,f)==(size_t)count&&!fclose(f));
        printf("%d output bytes, %.4f s, %.1f bytes/s\n",count,sec,count/sec);
        free(prefix);free(out);free(p);free(a.p);free(s.kv);close_expert(&e);return 0;
    }
    fprintf(stderr,"decode check | bench LENGTH REPEATS | run small|wide MODEL.f16 EXPERT.pm|EXPERT.read8|- greedy|categorical|guarded LENGTH PROMPT OUTPUT\n");
    return 1;
}

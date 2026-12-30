// Endogenous repetition stress test. No generated text is printed or executed.
#include "engine.h"
#include "cycle.h"
static const int window9[]={0,128,64,32};
static inline int arm_width9(int mode){
    return mode<8?window9[mode%4]:mode==8?0:(mode-9)%2?-32:CYCLE9;
}
static inline int arm_sample9(int mode){
    return (mode>=4&&mode<8)||mode>=11;
}
typedef struct {
    int mode,n,distinct,longest,maxcycle,repeated,periodic,projected,repeats;
    double seconds;
    uint64_t hash;
} Roll9;
static int less1289(const void *x,const void *y){
    __uint128_t a=*(__uint128_t*)x,b=*(__uint128_t*)y;return (a>b)-(a<b);
}
static Roll9 simulate9(const Binding9 *b,Stream9 *s,const uint8_t *prefix,int n,int mode,int seed){
    stream_reset9(s);Frame9 frame;
    Cycle9 trace={0};
    for(int i=0;i<127;i++){
        forecast9(b,s,&frame,prefix[i]);accept9(s,&frame,prefix[i+1]);
        if(mode>=9)cycle_push9(&trace,prefix[i]);
    }
    uint8_t x=prefix[127];
    uint8_t *bytes=malloc(n);assert(bytes);
    __uint128_t *grams=malloc(n*sizeof *grams);assert(grams);
    Rng rng={seed};
    int cat=arm_sample9(mode),median=mode==8,width=arm_width9(mode);
    Roll9 r={.mode=mode,.n=n};Duration9 track={0};
    int cycle=0,keep=0;
    double t=omp_get_wtime();
    for(int i=0;i<n;i++){
        forecast9(b,s,&frame,x);
        const uint8_t *ring=s->e.s->seen;
        uint64_t pos=s->e.s->pos;
        int period=full_period9(&s->lags,pos,128);
        Exit9 correction={0};
        if(mode>=9){
            cycle_push9(&trace,x);
            correction.exit=avoid9(&trace,&s->lags,frame.q,width<0?-width:0);
            correction.changed=correction.exit>=0;
        }else correction=project9(&s->lags,ring,pos,width,frame.q);
        r.projected+=correction.changed;
        int y=median?median_decode9(&s->lags,ring,pos,frame.q,&track):
                     !cat&&correction.changed?correction.exit:pick9(frame.q,cat,&rng);
        if(!cat && correction.period)assert(y!=correction.repeat);
        if(period){
            if(y==ring[(pos-period)&127]){
                keep++;r.repeats++;
                if(!cat && (width==128||mode>=9))assert(!"greedy failed to leave a full ring cycle");
            }else keep=0;
            r.periodic++;
        }else keep=0;
        if(keep>cycle)cycle=keep;
        bytes[i]=x=y;accept9(s,&frame,y);
    }
    r.seconds=omp_get_wtime()-t;
    r.hash=fm9_fingerprint(bytes,n);r.maxcycle=cycle;
    int seen[256]={0},run=0;__uint128_t v=0;
    for(int j=0;j<n;j++){
        r.distinct+=!seen[bytes[j]];seen[bytes[j]]=1;
        run=j&&bytes[j]==bytes[j-1]?run+1:1;if(run>r.longest)r.longest=run;
        v=(v<<8)|bytes[j];if(j>=15)grams[j-15]=v;
    }
    qsort(grams,n-15,sizeof *grams,less1289);
    for(int j=1;j<n-15;j++)r.repeated+=grams[j]==grams[j-1];
    free(grams);free(bytes);return r;
}
static void project_panel9(const Binding9 *b,const char *split){
    Spans9 d=data9(split);
    char path[360];snprintf(path,sizeof path,"runs/v9/scores/orbit_%s.%s.csv",b->parent.id,split);
    double (*r)[8]=calloc(d.n,sizeof *r);assert(r);
    #pragma omp parallel
    {
        Frame9 o;Stream9 s;
        stream_init9(&s,b);
        #pragma omp for schedule(dynamic,2)
        for(int j=0;j<d.n;j++){
            const uint8_t *x=d.x+(size_t)j*129;stream_reset9(&s);
            for(int i=0;i<128;i++){
                forecast9(b,&s,&o,x[i]);
                for(int k=0;k<4;k++){
                    double q[256];memcpy(q,o.q,sizeof q);
                    Exit9 a=project9(&s.lags,s.e.s->seen,s.e.s->pos,window9[k],q);
                    int y=x[i+1];r[j][k]-=log2(q[y])/128;r[j][k+4]+=a.changed;
                    assert(q[y]>=.5*o.q[y]);
                }
                accept9(&s,&o,x[i+1]);
            }
        }
        stream_close9(&s);
    }
    FILE *f=fopen(path,"w");assert(f);
    fputs("window,parent,w128,w64,w32,n0,n128,n64,n32\n",f);
    double acc[8]={0};
    for(int j=0;j<d.n;j++){
        fprintf(f,"%d",j);for(int i=0;i<8;i++){
            fprintf(f,",%.11f",r[j][i]);acc[i]+=r[j][i];
        }
        fputc('\n',f);
    }
    assert(!fclose(f));free(r);free(d.raw);
    for(int i=0;i<4;i++)printf("window=%d bpb=%.9f moves=%.0f\n",window9[i],acc[i]/d.n,acc[i+4]);
}
int main(int argc,char **argv){
    if(argc!=4 && argc!=6){
        fputs("orbits ID validate SPLIT | orbits ID sample|cycles N ROWS OUTPUT\n",stderr);return 2;
    }
    setvbuf(stdout,NULL,_IOLBF,0);
    char path[500];snprintf(path,sizeof path,"runs/v9/model/all_128000_bare_%s.ctl",argv[1]);
    Binding9 b;bind9(&b,argv[1],0,"all","runs/v9/model/128000.fm",path,1);
    if(!strcmp(argv[2],"validate")&&argc==4){
        project_panel9(&b,argv[3]);release_binding9(&b);return 0;
    }
    int extra=!strcmp(argv[2],"cycles"),modes=extra?4:9;
    assert((extra||!strcmp(argv[2],"sample"))&&argc==6);
    int n=parse_n9(argv[3],65536),rows=parse_n9(argv[4],256);assert(n>16);
    Spans9 d=data9("val");Roll9 *a=calloc(rows*modes,sizeof *a);assert(a);
    #pragma omp parallel
    {
        Stream9 s;stream_init9(&s,&b);
        #pragma omp for schedule(dynamic,1)
        for(int j=0;j<rows*modes;j++){
            int i=j/modes,mode=(j%modes+i)%modes;
            const uint8_t *x=d.x+(size_t)((37+i*97)%d.n)*129;
            a[i*modes+mode]=simulate9(&b,&s,x,n,mode+9*extra,1337+i);
        }
        stream_close9(&s);
    }
    FILE *f=fopen(argv[5],"wx");assert(f);
    fputs("prompt,mode,width,n,distinct,longest,maxcycle,periodic,stays,changes,repeat16,hash,seconds\n",f);
    for(int i=0;i<rows;i++)for(int k=0;k<modes;k++){
        Roll9 r=a[modes*i+k];
        fprintf(f,"%d,%s,%d,%d,%d,%d,%d,%d,%d,%d,%.9f,%016llx,%.8f\n",
           i,r.mode==8?"median":arm_sample9(r.mode)?"cat":"greedy",arm_width9(r.mode),n,
           r.distinct,r.longest,r.maxcycle,r.periodic,r.repeats,r.projected,
           (double)r.repeated/(n-15),(unsigned long long)r.hash,r.seconds);
    }
    assert(!fclose(f));release_binding9(&b);free(d.raw);free(a);
}

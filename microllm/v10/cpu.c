// Persistent resident fixed-rate daughter. Build from microllm with v10/Makefile.
#define _GNU_SOURCE
#include "parallel.h"
#include "stream9.h"
#include <time.h>
#include "reader.h"
#include "reader10.h"
#include "resident.h"
#include "step10.h"

_Static_assert(FM_D==(int)VT && FM_D==128,"private ring must match the parent");
enum { LEGACY, SPLIT, PARALLEL, PROFILE, NOOP, CACHED, BOTH, TABLE, PIPE, FULL, COUNT10 };
typedef struct {
    double parent,archive,ranks,copy,mix,sample,observe,commit_parent,publish,wait;
    uint64_t at_commit;
} Timing10;

typedef struct {
    Pulse10 ready,done,refresh;
    _Alignas(64) const Binding9 *bank;
    Stream9 *s;
    Frame9 *out;
    uint64_t pos;
    uint8_t x;
    int core,err,noop,commit;
    Hist10 *cache;
    pthread_t thread;
    _Alignas(64) uint8_t ring[FM_D];
} Worker10;

static inline double wall10(void){return omp_get_wtime();}
static double cpu10(void){
    struct timespec t;
    if(clock_gettime(CLOCK_PROCESS_CPUTIME_ID,&t))abort();
    return t.tv_sec+t.tv_nsec*1e-9;
}

// The same arithmetic and source order as depth_read9, with the first
// dependence on the current neural distribution delayed to join10.
static inline void read10(const Binding9 *b,Stream9 *s,DepthRead9 *out,uint8_t x,
                          const uint8_t *ring,uint64_t pos,Timing10 *tim,Hist10 *cache){
    const Scheme9 plan=b->plan;
    double t=tim?wall10():0;
    if(plan.support[FROZEN])intervals_push9(&b->bank,&s->history,x);
    if(tim){double now=wall10();tim->archive+=now-t;t=now;}
    Ranked9 live={.peak=0};
    if(plan.support[LIVE])live_ranks9(&live,ring,pos,&s->lags);
    out->rates=&b->control;
    out->guard=logistic9(s->belief.odds);
    memset(out->q,0,sizeof out->q);
    memset(out->next.coeff,0,sizeof out->next.coeff);
    carry_depth9(out,&s->belief,&live,&s->history,plan);
    if(tim){double now=wall10();tim->ranks+=now-t;t=now;}
    for(int k=0;k<SOURCES9;k++){
        int src=plan.first^k;
        if(!plan.support[src])continue;
        if(src==LIVE)live_read9(out,ring,pos,&live,plan.support[src]);
        else if(cache)bank_read10(cache,out,&b->bank,&s->history,plan.support[src],b->hot);
        else bank_read9(out,&b->bank,&s->history,plan.support[src],b->hot);
    }
    if(tim)tim->copy+=wall10()-t;
}
static inline void join10(Frame9 *o){
    for(int i=0;i<256;i++)o->cursor.q[i]+=o->cursor.rest*o->p[i];
    for(int i=0;i<256;i++)o->q[i]=agreed(o->p[i],o->cursor.q[i],o->cursor.guard);
}
static void *memory10(void *arg){
    Worker10 *w=arg;
    w->err=pin10(w->core);
    signal10(&w->done,JOB10);
    while(wait10(&w->ready)==JOB10){
        uint64_t pos=w->pos;
        if(w->commit){
            commit16(&w->s->e.core,w->s->e.s->ridge);
            signal10(&w->refresh,JOB10);
        }
        w->ring[(pos-1)&(FM_D-1)]=w->x;
        if(!w->noop)read10(w->bank,w->s,&w->out->cursor,w->x,w->ring,pos,NULL,w->cache);
        signal10(&w->done,JOB10);
    }
    return NULL;
}
static int start10(Worker10 *w,int core){
    memset(w,0,sizeof *w);
    atomic_init(&w->refresh.value,0);atomic_init(&w->ready.value,0);atomic_init(&w->done.value,0);
    w->core=core;
    int rc=pthread_create(&w->thread,NULL,memory10,w);
    if(rc)return rc;
    wait10(&w->done);
    if(w->err){signal10(&w->ready,STOP10);pthread_join(w->thread,NULL);}
    return w->err;
}
static void stop10(Worker10 *w){
    signal10(&w->ready,STOP10);
    if(pthread_join(w->thread,NULL))abort();
}

static inline void predict10(const Binding9 *b,Stream9 *s,Frame9 *out,uint8_t x,
                             int kind,Worker10 *w,Timing10 *tim,Hist10 *cache,const Projected10 *table){
    if(kind==LEGACY){forecast9(b,s,out,x);return;}
    uint64_t pos=s->e.s->pos+1;
    double t=tim?wall10():0;
    int refresh=0;
    if(kind>=TABLE&&pos>1&&s->e.s->ridge){
        s->e.s->ridge->labels[(pos-2)&15]=x;
        if(!((pos-1)&15)){
            if(w)refresh=1;
            else commit16(&s->e.core,s->e.s->ridge);
        }
    }
    if(w){
        w->commit=refresh;
        w->bank=b;w->s=s;w->x=x;w->out=out;w->pos=pos;w->cache=cache;w->noop=(kind==NOOP);
        signal10(&w->ready,JOB10);
        if(tim){double now=wall10();tim->publish+=now-t;t=now;}
    }
    float z[256];
    if(kind<TABLE)step9(&s->e,b->parent.mean,x,z);
    else{
        v_step10(kind==PIPE?NULL:table,refresh?&w->refresh:NULL,&s->e.core,s->e.s,x,z);
        if(b->parent.mean)mean_step9(s->e.s4,&s->e.s4st,x,z);
        else spin4_step(s->e.s4,&s->e.s4st,x,z);
        if(s->e.c)readout(s->e.c,s->e.s->history,z,0);
    }
    distribution(z,0,out->p);
    if(tim){
        double now=wall10();
        tim->parent+=now-t;
        if(pos>1&&!((pos-1)&15)&&s->e.s->ridge){tim->commit_parent+=now-t;tim->at_commit++;}
        t=now;
    }
    if(w){
        wait10(&w->done);
        if(tim)tim->wait+=wall10()-t;
    }
    if(!w||kind==NOOP)read10(b,s,&out->cursor,x,s->e.s->seen,pos,tim,cache);
    if(tim)t=wall10();
    join10(out);
    if(tim)tim->mix+=wall10()-t;
}

// The timed loop always ends with accept9 committed, including the final byte.
typedef struct { double seconds,cpu; Timing10 timing; } Row10;
static Row10 loop10(const Binding9 *b,Stream9 *s,const uint8_t *p,int np,uint8_t *dst,
                    int n,int cat,uint64_t seed,int kind,Worker10 *w,int probes,int policy,Hist10 *cache,const Projected10 *table){
    if(cache)memset(cache->key,0,sizeof cache->key);
    stream_reset9(s);Frame9 o;
    for(int i=0;i<np-1;i++){predict10(b,s,&o,p[i],kind,w,NULL,cache,table);accept9(s,&o,p[i+1]);}
    uint8_t x=p[np-1];Rng rng={seed};
    Row10 row={0};
    Timing10 *tim=probes?&row.timing:NULL;
    double ct=cpu10(),start=wall10();
    for(int k=0;k<n;k++){
        predict10(b,s,&o,x,kind,w,tim,cache,table);
        double t=tim?wall10():0;
        x=generate9(s,&o,cat,&rng,policy,NULL,x);
        if(tim){double now=wall10();tim->sample+=now-t;t=now;}
        accept9(s,&o,x);
        dst[k]=x;
        if(tim)tim->observe+=wall10()-t;
    }
    row.seconds=wall10()-start;row.cpu=cpu10()-ct;
    return row;
}
static void equal10(const void *a,const void *b,size_t n,const char *field,int step){
    if(memcmp(a,b,n)){
        const uint8_t *x=a,*y=b;
        size_t off=0;while(off<n&&x[off]==y[off])off++;
        fprintf(stderr,"mismatch step=%d field=%s offset=%zu\n",step,field,off);
        abort();
    }
}
#define SAME10(field) equal10(&(a.field),&(c.field),sizeof(a.field),#field,i)
static void audit10(const Binding9 *b,Worker10 *w,const uint8_t *p,int pattern,int n,int cat,int seed,Hist10 *cache,int kind,const Projected10 *table){
    if(cache)memset(cache->key,0,sizeof cache->key);
    Stream9 left,right;stream_init9(&left,b);stream_init9(&right,b);
    stream_reset9(&left);stream_reset9(&right);
    Rng ra={seed},rc=ra;
    Frame9 a={0},c={0};
    int x=p[0];
    for(int i=0;i<n+127;i++){
        forecast9(b,&left,&a,x);
        predict10(b,&right,&c,x,kind,w,NULL,cache,table);
        if(left.e.s->ridge)equal10(left.e.s->ridge,right.e.s->ridge,sizeof(Ridge8),"ridge",i);
        SAME10(p);SAME10(q);SAME10(cursor.q);SAME10(cursor.next.coeff);
        SAME10(cursor.guard);SAME10(cursor.rest);
        equal10(&left.lags,&right.lags,sizeof left.lags,"lags",i);
        assert(left.history.n==right.history.n);
        equal10(left.history.m,right.history.m,left.history.n*sizeof(Match9),"intervals",i);
        if(w)equal10(left.e.s->seen,w->ring,i+1<FM_D?i+1:FM_D,"ring",i);
        double mass=0;
        for(int k=0;k<256;k++){assert(c.q[k]>=0&&isfinite(c.q[k]));mass+=c.q[k];}
        assert(fabs(mass-1)<1e-12);
        int y=i<127?p[i+1]:generate9(&left,&a,cat,&ra,RING9,NULL,x);
        int z=i<127?p[i+1]:generate9(&right,&c,cat,&rc,RING9,NULL,x);
        SAME10(q);assert(y==z);
        if(i>=127&&pattern)y=pattern==1?' ':pattern==2?"abcdabc"[i%7]:(i*17)&255;
        accept9(&left,&a,y);accept9(&right,&c,y);
        equal10(&left.belief,&right.belief,sizeof left.belief,"belief",i);
        x=y;
    }
    stream_close9(&left);stream_close9(&right);
}
#undef SAME10

static const char *kinds10[]={"reference","inline","parallel","profile","empty","cache","both","table","pipeline","full"};
static void show10(FILE *f,const char *name,int cat,int r,int k,int order,int rep,int n,
                   const uint8_t *out,Row10 a){
    Timing10 t=a.timing;
    fprintf(f,"%s,%s,%d,%s,%d,%d,%d,%016llx,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%.9f,%llu,%.9f,%.9f\n",
        name,cat?"cat":"greedy",r,kinds10[k],order,rep,n,(unsigned long long)fm9_fingerprint(out,n),
        a.seconds,a.cpu,t.parent,t.archive,t.ranks,t.copy,t.mix,t.sample,t.observe,t.commit_parent,
        (unsigned long long)t.at_commit,t.publish,t.wait);
    fflush(f);
}

int cpu_bench(const char *path,const char *name,int core,int nr,int n,int reps,int pilot){
    assert(nr>0&&nr<=32&&n>0&&n<=16000000&&reps>0&&reps<=20);
    FILE *f=fopen(path,"wx");if(!f)return errno;
    fputs("model,mode,prompt,arm,order,rep,n,hash,seconds,cpu,parent,archive,ranks,copy,mix,sample,observe,commit_parent,commits,publish,wait\n",f);
    double begin=wall10();
    Binding9 b;known9(&b,name,128000,0,"all",1);
    double load=wall10()-begin;
    Projected10 *table=malloc(256*sizeof *table);assert(table);
    begin=wall10();project_inputs10(&b.base.core,table);
    printf("projection table %zu bytes in %.3f ms, optional histogram cache %zu bytes\n",
           256*sizeof *table,1e3*(wall10()-begin),sizeof(Hist10));
    Stream9 s;stream_init9(&s,&b);
    Spans9 d=data9("val");
    Worker10 worker;
    Hist10 *hist=calloc(1,sizeof *hist);assert(hist);
    uint8_t *out=malloc(n<512?512:n),*ref=malloc(n);assert(out&&ref);
    printf("%s load %.3f ms, bank %zu bytes, worker %zu bytes, ridge %d\n",name,1e3*load,
           b.bank.ram+hot_bytes9(b.hot)+sizeof(Param9),sizeof worker,s.e.s->ridge!=NULL);
    fflush(stdout);
    if(pilot){
        int err=start10(&worker,core);if(err)return err;
        int check[]={PARALLEL,BOTH,TABLE,PIPE,FULL};
        for(int k=0;k<5;k++)for(int j=0;j<6;j++)audit10(&b,check[k]==TABLE?NULL:&worker,d.x+((j*97+37)%d.n)*129,j<3?0:j-2,2048,j%2,1337+j,k%2?hist:NULL,check[k],table);
        stop10(&worker);
        printf("lockstep %s passed 65250 steps, including constant, periodic and binary stress\n",name);fflush(stdout);
    }
    for(int r=0;r<nr;r++)for(int cat=1;cat>=0;cat--)for(int rep=0;rep<reps;rep++){
        const uint8_t *p=d.x+((r*97+37)%d.n)*129;
        const int confirm[]={LEGACY,PARALLEL,TABLE,FULL};
        int arms=pilot?COUNT10:4;
        for(int j=0;j<arms;j++){
            int index=(r+cat+(rep%2?arms-1-j:j))%arms;
            int k=pilot?index:confirm[index];
            Worker10 *w=NULL;
            Hist10 *cache=k==CACHED||k==BOTH||(!cat&&k>=TABLE)?hist:NULL;
            if(k==PARALLEL||k==NOOP||k==BOTH||k>=PIPE){
                int err=start10(&worker,core);if(err)return err;w=&worker;
            }
            loop10(&b,&s,p,128,out,512,cat,1337,k,w,0,RING9,cache,table);
            Row10 a=loop10(&b,&s,p,128,out,n,cat,1337+r,k,w,pilot&&k>=PARALLEL&&k<=NOOP,RING9,cache,table);
            if(w)stop10(w);
            if(!j)memcpy(ref,out,n);else equal10(ref,out,n,"rollout",r);
            show10(f,name,cat,r,k,j,rep,n,out,a);
        }
    }
    stream_close9(&s);free(table);free(hist);free(out);free(ref);free(d.raw);release_binding9(&b);
    return fclose(f)?EIO:0;
}

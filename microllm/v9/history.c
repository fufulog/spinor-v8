// Same frozen large model, same 1 KiB previous reader as a control.
// The graph is an offline scoring object. Production reads use history.h.
#include "history.h"
#include "longgraph.h"
enum {VANILLA7=0,FILE7,STACK7,NBASE7};
static const char *base_name7[]={"raw","file","stack"};
typedef struct {
    int count,depth,hit,wrong,bank,fresh;
} Class7;
typedef struct {int n,label;Class7 items[MAXSET7];} Bag7;
typedef struct {Graph9 graph;double *pp[NBASE7];int peak;long long count;} Panel7;
static void collect7(void *arg,int g,const HistorySet7 *a){
    Bag7 *b=arg;
    assert(b->n<MAXSET7);
    b->items[b->n++]=(Class7){a->n,a->depth,a->count[b->label],a->count[b->label^0x5a],g,fresh7(a)};
}
static inline int to7(const Class7 *v,const Bag7 *b){
    if(!v->hit)return -1;
    for(int i=0;i<b->n;i++){
        const Class7 *j=b->items+i;
        if(j->bank==v->bank&&j->count==v->hit){
            assert(j->depth>v->depth);
            return i;
        }
    }
    assert(!"lost a surviving origin");return -1;
}
static Panel7 open_history7(const char *split,Design7 spec){
    double t0=omp_get_wtime();
    Reader7 r;assert(load_reader7(&r,"runs/v9/model/warm4096.reader"));
    PanelRM *s=open_rm(split,T7);
    int n=s->n;
    Panel7 p={.graph={calloc(n,sizeof(Example9)),n}};assert(p.graph.example);
    for(int a=0;a<NBASE7;a++){p.pp[a]=malloc(n*T7*sizeof(double));assert(p.pp[a]);}
    long long count=0;int peak=0,busy=0;
    #pragma omp parallel reduction(+:count) reduction(max:peak,busy)
    {
        float *lg=malloc(T7*256*4);assert(lg);
        Bank64 b;b64_init(&b);ReaderState state={0};ReaderTmp tmp;
        Present7 *c=malloc(sizeof *c);Bag7 *bags=malloc(2*sizeof *bags);
        assert(c&&bags);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<n;i++){
            TargetRM a=s->a[i];read_rm(s,i,lg);
            int pre=a.pre_len<RM_H?a.pre_len:RM_H;
            b64_reset(&b);b64_feed(&b,a.x-pre,pre);reset_reader7(&state);
            Example9 *e=p.graph.example+i;int capacity=0;
            for(int t=0;t<T7;t++){
                double q[256],raw[256];distribution(lg+t*256,0,raw);
                predict_reader7(&r,&state,&b,a.x[t],lg+256*t,&tmp,q);
                find7(&b,&state.live,c);
                if(c->n>busy)busy=c->n;
                // The observed label is used to score this fixed set only.
                int y=a.x[t+1];
                p.pp[VANILLA7][i*T7+t]=raw[y];
                p.pp[FILE7][i*T7+t]=tmp.base[y];
                p.pp[STACK7][i*T7+t]=q[y];
                Bag7 *now=bags+(t&1),*old=bags+1-(t&1);
                now->n=0;now->label=y;
                feed7(c,spec,collect7,now);
                if(t){
                    Slice9 prev=e->times[t-1];assert(prev.n==old->n);
                    for(int j=0;j<prev.n;j++)e->edge[prev.start+j].dest=to7(old->items+j,now);
                }
                if(e->n+now->n>capacity){
                    capacity=2*(e->n+now->n)+256;e->edge=realloc(e->edge,capacity*sizeof(Edge9));
                    assert(e->edge);
                }
                e->times[t]=(Slice9){e->n,now->n};
                if(now->n>peak)peak=now->n;
                for(int j=0;j<now->n;j++){
                    const Class7 *u=&now->items[j];
                    double z=1./u->count;
                    e->edge[e->n++]=(Edge9){z*u->hit,z*u->hit,z*u->wrong,u->bank,u->fresh,-1};
                }
                write_reader7(&state,&tmp,y);
            }
            count+=e->n;
            if(e->n){e->edge=realloc(e->edge,e->n*sizeof(Edge9));assert(e->edge);}
        }
        b64_free(&b);free(c);free(bags);free(lg);
    }
    p.peak=peak;p.count=count;free_rm(s);
    printf("history %s rows=%d avg=%.4f peak=%d peak_origins=%d sec=%.3f\n",
              split,n,(double)count/n/T7,peak,busy,omp_get_wtime()-t0);
    return p;
}
static void close_history7(Panel7 *p){
    for(int i=0;i<NBASE7;i++)free(p->pp[i]);
    release9(&p->graph);*p=(Panel7){0};
}
static int parent_name7(const char *name){
    for(int i=0;i<NBASE7;i++)if(!strcmp(name,base_name7[i]))return i;
    fprintf(stderr,"unknown parent %s\n",name);exit(2);
}
#ifndef HISTORY_LIB7
int main(int argc,char **argv){
    if(argc<4){
        fprintf(stderr,"history fit|val|test far|near|united|max|recent|older raw|file|stack ...\n");return 2;
    }
    setvbuf(stdout,NULL,_IOLBF,0);
    int fit=!strcmp(argv[1],"fit");
    const char *split=fit?"val":argv[1],*key=argv[2];Design7 spec=design7(key);
    Panel7 cal={0};if(fit)cal=open_history7("fit",spec);
    Panel7 val=open_history7(split,spec);
    for(int i=3;i<argc;i++){
        int b=parent_name7(argv[i]);char prefix[256],path[360];
        snprintf(prefix,sizeof prefix,"runs/v9/scores/history_%s_%s",key,base_name7[b]);
        snprintf(path,sizeof path,"%s.rates",prefix);Param9 u[2];
        if(fit){
            for(int k=0;k<=1;k++)u[k]=fit_graph9(&cal.graph,cal.pp[b],k);
            FILE *f=fopen(path,"wb");assert(f&&fwrite(u,sizeof u,1,f)==1&&!fclose(f));
        }
        FILE *f=fopen(path,"rb");assert(f&&fread(u,sizeof u,1,f)==1&&fgetc(f)==EOF&&!fclose(f));
        path_score9(&val.graph,val.pp[b],u,prefix,split);
    }
    close_history7(&cal);close_history7(&val);
}
#endif

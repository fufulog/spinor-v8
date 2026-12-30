#define main old_repo_main
#include "repo_memory.c"
#undef main
#include "shared7.h"
#include <time.h>

static int same(const Offers *x,const Offers *y) {
    return x->total==y->total && x->count==y->count && x->length==y->length &&
           x->distinct==y->distinct && x->winner==y->winner &&
           !memcmp(x->w,y->w,sizeof x->w) && !memcmp(x->extend,y->extend,sizeof x->extend);
}
static uint64_t check_row(const uint8_t *x,int take,int n,int verify){
    Working live={0};Bank64 b;b64_init(&b);
    b64_feed(&b,x-take,take);
    Prefix hist=prefix_new(take+n);
    for(int k=-take;k<0 && verify;k++)prefix_push(&hist,x[k]);
    uint64_t sum=0;
    for(int j=0;j<n;j++){
        working_observe(&live,x[j]);
        Offers got;
        shared7_offers(&b,&live,&got);
        sum+=(uint64_t)got.length+got.count*257+got.winner*131;
        if(verify){
            Offers ref;prefix_push(&hist,x[j]);prefix_offers(&hist,&ref,FLAT_OFFSET);
            assert(same(&got,&ref));
        }
    }
    prefix_free(&hist);b64_free(&b);
    return sum;
}
static void synthetic(void){
    uint8_t raw[RM_H+HISTORY];uint32_t seed=100;
    for(int iter=0;iter<230;iter++){
        int pre=iter<12?iter:iter<220?iter*3:RM_H;
        int live=iter<220?105:128;
        for(int i=0;i<pre+live;i++){
            seed=seed*1664525+1013904223;
            raw[i]=iter%7==0 && pre<1000?'a':(seed>>8)%(1+iter%21)+1;
        }
        if(iter>=220)for(int j=0;j<live;j++)raw[pre+j]=raw[pre-64+j];
        check_row(raw+pre,pre,live,1);
    }
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    const char *part=argv[1];int verify=!strcmp(argv[2],"verify");
    if(verify)synthetic();
    PanelRM *s=open_rm(part,4096);
    double t=omp_get_wtime();uint64_t sum=0;
    #pragma omp parallel for schedule(dynamic,1) reduction(+:sum)
    for(int i=0;i<s->n;i++){
        TargetRM a=s->a[i];int pre=a.pre_len<RM_H?a.pre_len:RM_H;
        sum+=check_row(a.x,pre,T7,verify);
    }
    double sec=omp_get_wtime()-t;
    printf("shared_index %s %s threads=%d n=%d sum=%llu sec=%.5f us_per_byte=%.6f "
           "file=%zu live=%zu scratch=%zu posterior=%zu rates=%zu\n",part,argv[2],omp_get_max_threads(),
           s->n*T7,(unsigned long long)sum,sec,1e6*sec/(s->n*T7),
           sizeof(Bank64)+RM_H*3+RM_IDX*4,sizeof(Working),sizeof(Offers),sizeof(Cursor9),sizeof(Rates));
    free_rm(s);
}

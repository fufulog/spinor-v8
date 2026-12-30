// Offline memory compiler. Context selection is greedy under a byte cap.
// No fitting on the validation or test packs. Online lookup lives in memory.h.
#include "memory.h"
#include <omp.h>
#include <unistd.h>
typedef struct {uint64_t key; uint8_t y;} Obs8;
enum { STEPS8=128, STEP_BYTES=129, FIT8=16000 };
static Obs8 *sorted(const uint8_t *raw,size_t nr){
    size_t n=nr*STEPS8;
    Obs8 *a=calloc(n,sizeof *a),*b=calloc(n,sizeof *b);assert(a&&b);
    for(size_t i=0;i<nr;i++){
        const uint8_t *x=raw+i*STEP_BYTES;uint64_t h=0;
        for(int t=0;t<STEPS8;t++){
            assert(x[t]&&x[t+1]);h=push8(h,x[t]);
            a[i*STEPS8+t]=(Obs8){__builtin_bswap64(h),x[t+1]};
        }
    }
    // Stable radix sort. Most recent byte is most significant in the sort key.
    for(int k=0;k<8;k++){
        size_t hist[256]={0},idx[256];
        for(size_t i=0;i<n;i++)hist[(uint8_t)(a[i].key>>(8*k))]++;
        size_t p=0;for(int j=0;j<256;j++){idx[j]=p;p+=hist[j];}
        for(size_t i=0;i<n;i++)b[idx[(uint8_t)(a[i].key>>(8*k))]++]=a[i];
        Obs8 *tmp=a;a=b;b=tmp;
    }
    free(b);return a;
}
// Choose up to four surprising successors. At each step maximize the reduction
// in binomial negative log likelihood conditional on the unselected labels.
static double fitrow(const Program *p,uint64_t key,int len,int count[256],uint8_t *val,int nv,int n,Row8 *out){
    assert(n>0);
    const Row8 *parent[PM_ORDER];int np=0;uint64_t mask=0;
    for(int k=1;k<len;k++){
        mask=(mask<<8)|255;
        const Row8 *r=plookup(p,key&mask);if(r)parent[np++]=r;
    }
    double base[256];
    for(int i=0;i<nv;i++){
        uint8_t y=val[i];double pr=p->prior[y];
        for(int k=0;k<np;k++){
            const Row8 *r=parent[k];int z=256,add=0;
            for(int j=0;j<PM_LABELS;j++){
                z-=r->mass[j];if(r->label[j]==y)add+=r->mass[j];
            }
            pr=(pr*z+add)*(1./256);
        }
        base[y]=pr;
    }
    *out=(Row8){.key=key};
    double unselected=1;int remain=n,chosen=0;
    for(int j=0;j<PM_LABELS&&remain>0;j++){
        int best=-1;double merit=0;
        for(int k=chosen;k<nv;k++){
            int y=val[k],c=count[y];double q=base[y]/unselected;
            if(q<=0||c<=remain*q||q>=1)continue;
            double u=c*log(c/(remain*q));
            if(c<remain)u+=(remain-c)*log((remain-c)/(remain*(1-q)));
            if(u>merit||(u==merit&&best>=0&&y<val[best])){best=k;merit=u;}
        }
        if(best<0||merit<0.5)break;
        int y=val[best];val[best]=val[chosen];val[chosen++]=y;
        remain-=count[y];unselected-=base[y];
    }
    if(!chosen||unselected<=0)return 0;
    // For S chosen labels, the unregularized residual scale is
    // (n-C_S)/(n*(1-P_S)). Add four prior observations, then round masses down.
    double scale=remain/unselected,alpha=4,loss_gain=0;
    int z=256;
    for(int j=0;j<chosen;j++){
        int y=val[j];double shift=(count[y]-scale*base[y])/(n+alpha);
        int q=(int)floor(256*shift);if(q<=0)continue;
        assert(q<z);z-=q;
        out->mass[j]=q;out->label[j]=y;
    }
    if(z==256)return 0;
    loss_gain=n*log(z*(1./256));
    for(int j=0;j<chosen;j++)if(out->mass[j]){
        int y=out->label[j];loss_gain+=count[y]*log1p(out->mass[j]/(z*base[y]));
    }
    // A conservative per-label cost in nats discourages one-off corrections.
    return loss_gain-0.5*chosen;
}
static Program *compile8(const Obs8 *obs,size_t n,size_t bytes,int order){
    assert(bytes>sizeof(Program) && bytes<=1U<<28 && order<=PM_ORDER&&order>0);
    uint32_t buckets=(bytes-sizeof(Program))/(PM_WAYS*sizeof(Row8));
    assert(psize(buckets)==bytes);
    Program *p=calloc(1,bytes);assert(p);
    memcpy(p->magic,"CONT8v1",8);p->buckets=buckets;p->order=order;p->labels=PM_LABELS;
    p->records=n/STEPS8;p->symbols=n;
    double *scores=calloc(buckets*PM_WAYS,sizeof(double));assert(scores);
    size_t freqs[256]={0};for(size_t i=0;i<n;i++)freqs[obs[i].y]++;
    for(int i=0;i<256;i++)p->prior[i]=(freqs[i]+.5)/(n+128.);
    uint8_t val[256];int counts[256]={0};
    // First select by local training utility. Refit the survivors in ascending
    // order, as a longer context can displace a parent in the first pass.
    for(int pass=0;pass<2;pass++)for(int d=1;d<=order;d++){
        uint64_t mask=UINT64_MAX<<((8-d)*8);
        for(size_t at=0;at<n;){
            uint64_t prefix=obs[at].key&mask,key=__builtin_bswap64(prefix);
            size_t stop=at+1;
            while(stop<n&&(obs[stop].key&mask)==prefix)stop++;
            int size=(int)(stop-at);
            if(size>=3&&(key>>((d-1)*8)) && (!pass||plookup(p,key))){
                int nv=0;
                for(size_t i=at;i<stop;i++){
                    uint8_t y=obs[i].y;if(!counts[y]++)val[nv++]=y;
                }
                Row8 r;
                double utility=fitrow(p,key,d,counts,val,nv,size,&r);
                for(int i=0;i<nv;i++)counts[val[i]]=0;
                if(pass){
                    size_t idx=(size_t)(plookup(p,key)-p->row);
                    if(utility>0)p->row[idx]=r;else p->row[idx]=(Row8){0};
                }else if(utility>0){
                    size_t j=pbucket(p,key),slot=j;
                    for(int k=1;k<PM_WAYS;k++)if(scores[j+k]<scores[slot])slot=j+k;
                    if(utility>scores[slot]){scores[slot]=utility;p->row[slot]=r;}
                }
            }
            at=stop;
        }
    }
    for(size_t i=0;i<(size_t)buckets*PM_WAYS;i++)p->rows+=!!p->row[i].key;
    free(scores);assert(valid_program(p,bytes));return p;
}
#ifndef PM_LIB
int main(int argc,char **argv){
    if(argc!=3){fprintf(stderr,"compile TRAIN_SPANS OUTPUT_DIRECTORY\n");return 1;}
    setvbuf(stdout,NULL,_IOLBF,0);
    FILE *f=fopen(argv[1],"rb");assert(f);
    uint8_t *data=malloc(FIT8*STEP_BYTES);assert(data&&fread(data,STEP_BYTES,FIT8,f)==FIT8);fclose(f);
    for(int fold=0;fold<3;fold++){
        size_t nr=fold==2?FIT8:FIT8/2;
        double st=omp_get_wtime();Obs8 *obs=sorted(data+(fold==1?nr:0)*STEP_BYTES,nr);
        printf("fold %d, %zu labels, sorted %.3f s\n",fold,nr*STEPS8,omp_get_wtime()-st);
        for(int kib=64;kib<=1024;kib*=4){
            st=omp_get_wtime();
            size_t bytes=kib*1024u;Program *p=compile8(obs,nr*STEPS8,bytes,8);
            char path[512];snprintf(path,sizeof path,"%s/f%d.%d.pm",argv[2],fold,kib);
            FILE *o=fopen(path,"wbx");assert(o&&fwrite(p,1,bytes,o)==bytes&&!fclose(o));
            Program *copy=pload(path);assert(!memcmp(p,copy,bytes));free(copy);
            int hist[9]={0};
            for(uint32_t i=0;i<p->buckets*PM_WAYS;i++)if(p->row[i].key)hist[8-__builtin_clzll(p->row[i].key)/8]++;
            printf("  %4d KiB %u/%u cells %.3f s orders",kib,p->rows,p->buckets*PM_WAYS,omp_get_wtime()-st);
            for(int d=1;d<=8;d++)printf(" %d",hist[d]);
            puts("");free(p);
        }
        free(obs);
    }
    free(data);return 0;
}
#endif

// Reuse the old proxy features, corpus slice and scoring convention, changing
// only the grouping operator. The archived files and code remain untouched.
#define main old_tail_main
#include "../probes/tail/tail_ablation.c"
#undef main
enum { FILES=16, LEN=4096 };
typedef struct {
    long n,over,gate,acceptable,miss;
    double groups,bpb,kl,l2,max_kl_gap,max_bound_gap;
} Total;

// Binary counter over ALL M blocks. Remove the selected set inside each
// surviving element. In particular a residual need not be an interval.
static int partition(int M,const uint8_t *sel,int id[MAXBLK],int mode) {
    int groups=0;
    for (int b=0;b<M;b++) id[b]=-1;
    if (!mode) {
        Group a[MAXBLK];
        groups=cover_unselected(M,sel,a);
        for(int i=0;i<groups;i++)
            for(int j=0;j<a[i].len;j++) id[a[i].start+j]=i;
    } else {
        int first=0;
        while(first<M) {
            int size=1;
            while(size*2<=M-first) size*=2;
            int alive=0;
            for(int j=first;j<first+size;j++) if(!sel[j]) {id[j]=groups;alive=1;}
            groups+=alive;
            first+=size;
        }
        assert(groups<=popcount_int((unsigned)M));
    }
    for(int j=0;j<M;j++) assert((id[j]<0)==!!sel[j] && id[j]<groups);
    return groups;
}
static void run_file(const uint8_t *doc,Total stat[2],double *ref,long *tail,long *mid) {
    float *keys=build_keys(doc,LEN);
    Blocks B=build_blocks(doc,LEN,keys);
    for(int t=4;t<=LEN-2;t++) {
        int n=t-3, M=(n-SINK+BLK-1)/BLK-WLOC;
        if(M<=0) continue;
        (*mid)++;
        const float *q=keys+(size_t)t*DIM;
        uint8_t selected[MAXBLK]={0};
        double score[MAXBLK];
        for(int b=0;b<M;b++) {
            score[b]=-1.e300;
            for(int h=0;h<SUB;h++)
                score[b]=fmax(score[b],dotf(q,B.sdir+((size_t)b*SUB+h)*DIM,DIM));
        }
        for(int j=0;j<KMAX && j<M;j++) {
            int best=-1;
            for(int b=0;b<M;b++)
                if(!selected[b] && (best<0 || score[b]>score[best])) best=b;
            assert(best>=0);selected[best]=1;
        }
        if(M<=KMAX) continue;
        (*tail)++;
        double logit[LEN],hist[V]={0},Z=0;
        for(int r=0;r<n;r++) {
            logit[r]=8.*dotf(q,keys+(size_t)(3+r)*DIM,DIM);
            double w=exp(logit[r]);
            hist[doc[r+4]]+=w;
            Z+=w;
        }
        *ref+=-log2(.99*hist[doc[t+1]]/Z+.01/V);
        for(int mode=0;mode<2;mode++) {
            Total *z=stat+mode;
            int id[MAXBLK];
            int ng=partition(M,selected,id,mode);
            z->n++;z->groups+=ng;z->over+=ng>popcount_int((unsigned)M);
            double avg[MAXBLK]={0},mass[MAXBLK]={0},h[V]={0},zh=0,kl_term=0;
            int size[MAXBLK]={0};
            for(int b=0;b<M;b++) if(id[b]>=0) {
                size[id[b]]+=BLK;
                for(int r=0;r<BLK;r++) avg[id[b]]+=logit[SINK+b*BLK+r];
            }
            for(int g=0;g<ng;g++) {assert(size[g]);avg[g]/=size[g];mass[g]=exp(avg[g]);}
            for(int r=0;r<n;r++) {
                int g=r>=SINK && r<SINK+M*BLK?id[(r-SINK)/BLK]:-1;
                double w=g<0?exp(logit[r]):mass[g];
                if(g>=0) kl_term+=w*(avg[g]-logit[r]);
                h[doc[r+4]]+=w;zh+=w;
            }
            double kl=log(Z/zh),gap=fabs(kl_term/zh),l2=0;
            for(int i=0;i<V;i++) {
                double d=hist[i]/Z-h[i]/zh;
                l2+=d*d;
            }
            l2=sqrt(l2);
            double bound=sqrt(2*fmax(kl,0));
            assert(kl>=-1.e-10 && gap<1.e-10 && l2<=bound+1.e-10);
            z->l2+=l2;z->kl+=kl;
            z->bpb+=-log2(.99*h[doc[t+1]]/zh+.01/V);
            z->gate+=bound<=.1;z->acceptable+=l2<=.1;z->miss+=bound<=.1 && l2>.1;
            z->max_kl_gap=fmax(z->max_kl_gap,gap);
            z->max_bound_gap=fmax(z->max_bound_gap,l2-bound);
        }
    }
    free(keys);free(B.bsum);free(B.bmean);free(B.sdir);free(B.bhist);
}
int main(void) {
    init_feat();
    size_t n;uint8_t *data=read_file("data/blood_val.bin",&n);
    const uint8_t *docs[FILES]={0};int files=0;
    for(size_t start=0;start<n && files<FILES;) {
        const uint8_t *e=memchr(data+start,0,n-start);
        size_t end=e?(size_t)(e-data):n;
        if(end-start>=LEN) docs[files++]=data+start;
        start=end+1;
    }
    assert(files==FILES);
    Total stat[FILES][2]={0};double ref[FILES]={0};
    long tail[FILES]={0},mid[FILES]={0};
    #pragma omp parallel for schedule(dynamic,1)
    for(int i=0;i<FILES;i++) run_file(docs[i],stat[i],ref+i,tail+i,mid+i);
    puts("method,n_tail,n_middle,mean_groups,popcount_violations,mean_KL,mean_L2,exact_bpb,bpb,delta,gate_010,actual_010,miss_010,max_KL_identity_gap");
    for(int j=0;j<2;j++) {
        Total u={0};double base=0;long a=0,b=0;
        for(int i=0;i<FILES;i++) {
            Total v=stat[i][j];
            u.n+=v.n;u.groups+=v.groups;u.over+=v.over;
            u.l2+=v.l2;u.kl+=v.kl;u.bpb+=v.bpb;
            u.gate+=v.gate;u.acceptable+=v.acceptable;u.miss+=v.miss;
            u.max_kl_gap=fmax(u.max_kl_gap,v.max_kl_gap);
            base+=ref[i];a+=tail[i];b+=mid[i];
        }
        assert(a==52144 && b==56240 && u.n==a && fabs(base/a-2.927919)<1.e-6);
        if(!j) assert(u.over==45705 && fabs(u.bpb/a-3.100172)<1.e-6);
        printf("%s,%ld,%ld,%.8f,%ld,%.8f,%.8f,%.8f,%.8f,%.8f,%ld,%ld,%ld,%.3g\n",
            j?"merge_then_subtract":"split_runs",a,b,u.groups/a,u.over,u.kl/a,u.l2/a,
            base/a,u.bpb/a,(u.bpb-base)/a,u.gate,u.acceptable,u.miss,u.max_kl_gap);
    }
    free(data);return 0;
}

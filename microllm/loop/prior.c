// Cache the eight pre-update logits of the archived written predictor.
// An independent call to the archived learner checks the loss and performs
// the one and only state update. No change to the original benchmark.
#include "../daughter/replay.h"
#include "../written/machine.c"

static void path_before(const WModel *w, const WMemory *m, const CStat *src,
                        const float parent[8], const float daughter[8], uint8_t y,
                        float out[8]) {
    Read q;
    lookup(w,m,src,&q);
    Input p;
    unsigned node=1;
    for (unsigned k=0;k<8;k++) {
        out[k]=(float)(daughter[k]+correction(w,&m->s,&q,node,k,parent[k],daughter[k],&p));
        node=2*node+((y>>(7-k))&1);
    }
}
int main(int argc,char **argv) {
    if(argc!=5 || (strcmp(argv[1],"m3") && strcmp(argv[1],"v5")) ||
        (strcmp(argv[2],"train") && strcmp(argv[2],"val") && strcmp(argv[2],"test")) ||
        (strcmp(argv[3],"42") && strcmp(argv[3],"43") && strcmp(argv[3],"44")))
        die("usage: prior PARENT SPLIT SEED OUTPUT");
    const char *arm=argv[1],*split=argv[2],*seed=argv[3];
    int fit=!strcmp(split,"train");
    double start=omp_get_wtime();
    char path[256];
    snprintf(path,sizeof(path),"data/blood_%s.bin",split);Bytes data=read_bytes(path);
    snprintf(path,sizeof(path),"runs/daughter/paths/%s.%s.bin",arm,split);Bytes parent=read_bytes(path);
    snprintf(path,sizeof(path),"runs/written/trace/%s.%s.%s.bin",arm,split,seed);Bytes daughter=read_bytes(path);
    snprintf(path,sizeof(path),"runs/written/index/corpus.%s.bin",split);Bytes src=read_bytes(path);
    snprintf(path,sizeof(path),"runs/written/models/%s.%s.full.bin",arm,seed);
    WModel *init=alloc(1,sizeof(*init));
    if(written_load(path,init)||init->flags!=W_ALL) die("missing or invalid readout");
    Doc *docs;size_t n=schedule_files(data,parent,fit,&docs);
    if (parent.size!=daughter.size || src.size!=parent.size/sizeof(PathRow)*SCORED*8*sizeof(CStat))
        die("cache length mismatch");
    const PathRow *a=(const PathRow*)parent.data,*b=(const PathRow*)daughter.data;
    PathRow *dst=alloc(1,parent.size);
    double maxerr=0,total=0;
    #pragma omp parallel reduction(max:maxerr) reduction(+:total)
    {
        WModel *w=alloc(1,sizeof *w);
        WMemory *m=alloc(1,sizeof *m);
        #pragma omp for schedule(dynamic,1)
        for(size_t d=0;d<n;d++) {
            *w=*init; written_reset(m);
            size_t p=docs[d].start;double bits=0;
            for(size_t j=docs[d].first;j<docs[d].first+docs[d].count;j++) {
                if (a[j].file_start!=b[j].file_start||a[j].window_start!=b[j].window_start) die("unaligned rows");
                dst[j].file_start=a[j].file_start;dst[j].window_start=a[j].window_start;
                size_t target=a[j].window_start+SEQ-SCORED+1;
                written_prime(w,m,data.data+p,target-p);
                p=target;
                for(unsigned k=0;k<SCORED;k++) {
                    uint8_t y=data.data[p++];
                    const CStat *h=(const CStat*)src.data+8*(j*SCORED+k);
                    float *z=dst[j].logit[k];
                    path_before(w,m,h,a[j].logit[k],b[j].logit[k],y,z);
                    WScore r=written_learn(w,m,h,a[j].logit[k],b[j].logit[k],y,.002f);
                    double l=0;
                    for(unsigned i=0;i<8;i++) l+=loss(z[i],(y>>(7-i))&1);
                    if(!isfinite(l+r.predicted)) die("nonfinite");
                    maxerr=fmax(maxerr,fabs(l-r.predicted));
                    bits+=r.predicted*invln2;
                }
            }
            docs[d].result.predicted=bits;total+=bits;
        }
        free(w);free(m);
    }
    if(maxerr>1.e-5) die("pre-update branch mismatch");
    if(!fit) {
        snprintf(path,sizeof(path),"runs/written/%s/%s.%s.full.csv",split,arm,seed);
        FILE *f=fopen(path,"r");char line[1024];
        if(!f||!fgets(line,sizeof line,f)) die("missing saved evaluation");
        for(size_t d=0;d<n;d++) {
            size_t off,len;double bits;
            if(!fgets(line,sizeof line,f)||sscanf(line,"%zu,%zu,%*f,%lf",&off,&len,&bits)!=3 ||
                off!=docs[d].start||len!=docs[d].count*SCORED||
                fabs(bits-docs[d].result.predicted)>1e-6) die("old predictor file score mismatch");
        }
        if(fgetc(f)!=EOF||ferror(f)) die("extra saved scores");
        fclose(f);
    }
    FILE *out=fopen(argv[4],"wbx");
    if(!out||fwrite(dst,1,parent.size,out)!=parent.size||fclose(out)) die("cannot save cache");
    fprintf(stderr,"%s %s %s, %zu files, %.9f BPB, max rounding %.3g nats, %.2fs\n",arm,split,seed,n,
            total/(parent.size/sizeof(PathRow)*SCORED),maxerr,omp_get_wtime()-start);
    free(dst);free(init);free(docs);
    munmap((void*)data.data,data.size);munmap((void*)parent.data,parent.size);
    munmap((void*)daughter.data,daughter.size);munmap((void*)src.data,src.size);
}

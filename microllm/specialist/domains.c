// Build and query four independent training-only memory indices. The
// expert is chosen from the leading file path before scoring any bytes.
#include "../daughter/replay.h"
#include "../written/corpus.h"
#include "domain.h"

static void release(Bytes b) {munmap((void*)b.data,b.size);}
static size_t boundary(Bytes train) {
    Bytes paths=read_bytes("runs/daughter/paths/m3.train.bin");
    Doc *docs;size_t n=schedule_files(train,paths,1,&docs);
    size_t p=docs[n-1].start;
    const uint8_t *end=memchr(train.data+p,0,train.size-p);
    if(!end) die("missing file boundary");
    free(docs);release(paths);
    return end-train.data+1;
}

static void compile_domains(const char *dst) {
    Bytes data=read_bytes("data/blood_train.bin");
    size_t first=boundary(data);
    uint8_t *buf=alloc(data.size+1,1);
    size_t symbols=0;
    for(int j=0;j<EXPERTS;j++) {
        double t=omp_get_wtime();
        // Retain the cutoff in the header. Never copy the fit prefix.
        size_t at=first,docs=0;
        for(size_t f=first;f<data.size;) {
            const uint8_t *nul=memchr(data.data+f,0,data.size-f);
            size_t end=nul?(size_t)(nul-data.data):data.size;
            int id=domain(data.data+f,end-f);
            if(id<0) die("missing training file route");
            if(id==j) {
                memcpy(buf+at,data.data+f,end-f);at+=end-f;
                buf[at++]=0;docs++;
            }
            f=end+1;
        }
        char path[4096];
        if(snprintf(path,sizeof path,"%s/%s.bin",dst,domain_names[j])>=(int)sizeof path ||
           corpus_build(path,buf,at,first)) die("cannot create specialist");
        Bytes db=read_bytes(path);
        Corpus c;
        if(corpus_view(&c,db.data,db.size)||c.h->first!=first) die("specialist failed validation");
        fprintf(stderr,"%s: %zu docs after offset %zu, %u symbols, %zu bytes, %.2fs\n",
                domain_names[j],docs,first,c.h->n,db.size,omp_get_wtime()-t);
        symbols+=c.h->n;release(db);
    }
    Bytes all=read_bytes("runs/written/index/corpus.bin");Corpus c;
    if(corpus_view(&c,all.data,all.size) || c.h->first!=first || c.h->n!=symbols)
        die("specialists do not partition the reference source index");
    release(all);release(data);free(buf);
}

static void infer(const char *dir,const char *split,const char *outname,int wrong) {
    int fit=!strcmp(split,"train");
    if(!fit && strcmp(split,"val") && strcmp(split,"test")) die("bad split");
    char path[4096];
    snprintf(path,sizeof path,"data/blood_%s.bin",split);
    Bytes data=read_bytes(path);
    snprintf(path,sizeof path,"runs/daughter/paths/m3.%s.bin",split);
    Bytes paths=read_bytes(path);
    Doc *docs;size_t n=schedule_files(data,paths,fit,&docs);
    const PathRow *w=(const PathRow*)paths.data;
    size_t count=paths.size/sizeof(*w)*SCORED;
    CStat *out=alloc(count*8,sizeof *out);
    double t=omp_get_wtime();
    size_t done=0;
    for(int a=0;a<EXPERTS;a++) {
        if(snprintf(path,sizeof path,"%s/%s.bin",dir,domain_names[a])>=(int)sizeof path) die("bad path");
        Bytes idx=read_bytes(path);
        Corpus c;
        if(corpus_view(&c,idx.data,idx.size)) die("bad specialist index");
        #pragma omp parallel for schedule(dynamic,1) reduction(+:done)
        for(size_t d=0;d<n;d++) {
            size_t cursor=docs[d].start;
            int id=domain(data.data+cursor,data.size-cursor);
            if(id<0) die("missing query route");
            if((id^wrong)!=a) continue;
            CState state;corpus_reset(&c,&state);
            for(size_t j=docs[d].first;j<docs[d].first+docs[d].count;j++) {
                size_t p=w[j].window_start+SEQ-SCORED+1;
                if(fit && p+SCORED>c.h->first) die("overlap with fit data");
                corpus_prime(&c,&state,data.data+cursor,p-cursor);
                for(unsigned k=0;k<SCORED;k++)
                    corpus_observe(&c,&state,data.data[p+k],out+8*(j*SCORED+k));
                cursor=p+SCORED;done+=SCORED;
            }
        }
        release(idx);
    }
    if(done!=count) die("incomplete specialist routes");
    FILE *f=fopen(outname,"wbx");
    if(!f || fwrite(out,sizeof *out,count*8,f)!=count*8 || fclose(f)) die("cannot save paths");
    fprintf(stderr,"%s %s, %zu predictions, %zu files, %.2fs\n",split,wrong?"wrong":"routed",count,n,omp_get_wtime()-t);
    free(out);free(docs);release(data);release(paths);
}
int main(int argc,char **argv) {
    if(argc==3 && !strcmp(argv[1],"build")) compile_domains(argv[2]);
    else if(argc==5 && (!strcmp(argv[1],"routed")||!strcmp(argv[1],"wrong")))
        infer(argv[2],argv[3],argv[4],!strcmp(argv[1],"wrong"));
    else die("usage: domains build DIR | domains (routed|wrong) DIR SPLIT NEW_PATHS");
}

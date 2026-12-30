// Archive only pre-label queries. These are shared by all parents and
// adapter seeds. A training or evaluation file never inherits another file.
#include "../daughter/replay.h"
#include "program.h"
int main(int argc,char **argv) {
    if(argc!=4 || (strcmp(argv[1],"train") && strcmp(argv[1],"val") && strcmp(argv[1],"test")))
        die("usage: recall SPLIT STEPS NEW_OUTPUT");
    char *end;
    unsigned steps=(unsigned)strtoul(argv[2],&end,10);
    if(!argv[2][0]||*end||steps>L_BOUND) die("invalid step count");
    char file[256];
    snprintf(file,sizeof file,"data/blood_%s.bin",argv[1]);Bytes data=read_bytes(file);
    snprintf(file,sizeof file,"runs/daughter/paths/m3.%s.bin",argv[1]);Bytes src=read_bytes(file);
    const PathRow *row=(const PathRow*)src.data;
    Doc *docs;
    size_t n=schedule_files(data,src,!strcmp(argv[1],"train"),&docs);
    size_t total=src.size/sizeof(*row)*SCORED;
    LQuery *out=alloc(total,sizeof *out);
    LProgram program;loop_compile(&program);
    double t=omp_get_wtime();
    size_t transported=0,used=0;
    #pragma omp parallel reduction(+:transported,used)
    {
        LMemory *m=alloc(1,sizeof *m);
        #pragma omp for schedule(dynamic,1)
        for(size_t d=0;d<n;d++) {
            loop_reset(m);
            size_t pos=docs[d].start;
            for(size_t j=docs[d].first;j<docs[d].first+docs[d].count;j++) {
                size_t target=row[j].window_start+SEQ-SCORED+1;
                if(pos>target) die("bad prime offset");
                loop_prime(m,data.data+pos,target-pos);
                pos=target;
                for(unsigned k=0;k<SCORED;k++) {
                    LQuery *q=out+j*SCORED+k;
                    loop_query(&program,m,steps,q);
                    transported+=q->h[10].n>0;
                    used+=q->h[2].n>0||q->h[6].n>0;
                    loop_feed(m,data.data[pos++],1);
                }
            }
        }
        free(m);
    }
    FILE *f=fopen(argv[3],"wbx");
    if(!f||fwrite(out,sizeof *out,total,f)!=total||fclose(f)) die("cannot save queries");
    fprintf(stderr,"%s %u steps, %zu bytes, %zu matching, %zu name transports, %.2fs, %zu bytes per query\n",
            argv[1],steps,total,used,transported,omp_get_wtime()-t,sizeof(LQuery));
    free(out);free(docs);
    munmap((void*)data.data,data.size);munmap((void*)src.data,src.size);
}

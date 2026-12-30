#include "../daughter/replay.h"
#include "field.h"
int main(int argc,char **argv) {
    if(argc!=4 || (strcmp(argv[1],"m3") && strcmp(argv[1],"v5")) ||
       (strcmp(argv[2],"train") && strcmp(argv[2],"val")&&strcmp(argv[2],"test")))
       die("usage: field_cache PARENT SPLIT NEW_OUTPUT");
    char file[256];
    snprintf(file,sizeof file,"data/blood_%s.bin",argv[2]); Bytes data=read_bytes(file);
    snprintf(file,sizeof file,"runs/daughter/paths/%s.%s.bin",argv[1],argv[2]); Bytes paths=read_bytes(file);
    snprintf(file,sizeof file,"runs/loop/cache/phase.%s.%s.bin",argv[1],argv[2]);Bytes raw=read_bytes(file);
    if(raw.size!=paths.size/sizeof(PathRow)*SEQ*sizeof(PState)) die("phase length mismatch");
    const PathRow *w=(const PathRow*)paths.data;
    const PState *state=(const PState*)raw.data;
    Doc *docs;size_t n=schedule_files(data,paths,!strcmp(argv[2],"train"),&docs);
    size_t count=paths.size/sizeof(PathRow)*SCORED;
    PQuery *out=alloc(count,sizeof(*out));
    double t=omp_get_wtime();
    #pragma omp parallel
    {
        PMemory *m=alloc(1,sizeof *m);
        #pragma omp for schedule(dynamic,1)
        for(size_t d=0;d<n;d++) {
            field_reset(m);
            size_t last=0;
            for(size_t j=docs[d].first;j<docs[d].first+docs[d].count;j++) {
                if(last && w[j].window_start+1!=last) die("non-contiguous phase schedule");
                for(unsigned k=0;k<SEQ;k++) {
                    const PState *s=state+j*SEQ+k;
                    if(k>=SEQ-SCORED) field_query(m,s,out+j*SCORED+(k-(SEQ-SCORED)));
                    field_store(m,s,data.data[w[j].window_start+k+1]);
                }
                last=w[j].window_start+SEQ+1;
            }
        }
        free(m);
    }
    FILE *f=fopen(argv[3],"wbx");
    if(!f||fwrite(out,sizeof *out,count,f)!=count||fclose(f)) die("cannot save neighbors");
    fprintf(stderr,"%s %s %zu queries from %zu files, %.2fs\n",argv[1],argv[2],count,n,omp_get_wtime()-t);
    free(out);free(docs);
    munmap((void*)data.data,data.size);munmap((void*)paths.data,paths.size);munmap((void*)raw.data,raw.size);
}

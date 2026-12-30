#include "../daughter/replay.h"
#include "source.h"

int main(int argc,char **argv) {
    if(argc<4) die("index build STRIDE NEW_FILE | index lookup INDEX SPLIT NEW_FILE");
    Bytes train=read_bytes("data/blood_train.bin"),paths=read_bytes("runs/daughter/paths/m3.train.bin");
    Doc *doc;
    size_t count=schedule_files(train,paths,1,&doc);
    size_t last=doc[count-1].start;
    const uint8_t *nul=memchr(train.data+last,0,train.size-last);
    if(!nul) die("missing training boundary");
    size_t start=(size_t)(nul-train.data)+1;
    free(doc);
    munmap((void*)paths.data,paths.size);
    double t=omp_get_wtime();
    if(!strcmp(argv[1],"build") && argc==4) {
        if(strcmp(argv[2],"1") && strcmp(argv[2],"2") && strcmp(argv[2],"4") &&
           strcmp(argv[2],"8") && strcmp(argv[2],"16")) die("expected stride 1, 2, 4, 8 or 16");
        if(source_build(argv[3],train.data,train.size,start,(unsigned)atoi(argv[2]))) die("index failed");
        fprintf(stderr,"train offset %zu, %zu bytes available after %zu fit files, stride %s, %.2fs\n",
                start,train.size-start,count,argv[2],omp_get_wtime()-t);
    } else if (!strcmp(argv[1],"lookup") && argc==5) {
        if(strcmp(argv[3],"train") && strcmp(argv[3],"val") && strcmp(argv[3],"test")) die("invalid split");
        Bytes index=read_bytes(argv[2]);WSource db;
        if(source_view(&db,train.data,train.size,index.data,index.size) || db.first!=start) die("invalid source index");
        char name[256];
        snprintf(name,sizeof name,"data/blood_%s.bin",argv[3]);
        Bytes data=read_bytes(name);
        snprintf(name,sizeof name,"runs/daughter/paths/m3.%s.bin",argv[3]);
        paths=read_bytes(name);
        int training=!strcmp(argv[3],"train");
        count=schedule_files(data,paths,training,&doc);
        const PathRow *row=(const PathRow*)paths.data;
        size_t n=paths.size/sizeof(*row)*SCORED;
        WFound *out=alloc(n,sizeof(*out));
        #pragma omp parallel for schedule(dynamic,1)
        for (size_t i=0;i<count;i++) {
            size_t off=doc[i].start;
            for (size_t j=doc[i].first;j<doc[i].first+doc[i].count;j++) {
                size_t p=row[j].window_start+SEQ-SCORED+1;
                if (training && p+SCORED>start) die("source contains a fit target");
                for (int k=0;k<SCORED;k++)
                    source_query(&db,data.data+off,p+k-off,out+j*SCORED+k);
            }
        }
        FILE *f=fopen(argv[4],"wbx");
        if(!f || fwrite(out,sizeof(*out),n,f)!=n || fclose(f)) die("lookup write failed");
        fprintf(stderr,"%s %zu offsets, %zu lookups in %.2fs\n",argv[3],db.count,n,omp_get_wtime()-t);
        free(out);free(doc);munmap((void*)data.data,data.size);
        munmap((void*)paths.data,paths.size);munmap((void*)index.data,index.size);
    } else die("invalid index arguments");
    munmap((void*)train.data,train.size);
    return 0;
}

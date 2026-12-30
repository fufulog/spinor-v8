// Resumable known-input cache. Keep the original scalar implementation for
// reference and use the checked block implementation for subsequent studies.
#include "windows.h"
#include "block7.h"
#include <errno.h>
#include <omp.h>
#include <unistd.h>
#include <sys/stat.h>
enum { HORIZON=4096, NLOG=HORIZON*CVOC };
static CModel backbone;
static uint8_t *read_pack(const char *path,size_t *len){
    FILE *f=fopen(path,"rb");assert(f&&!fseek(f,0,SEEK_END));
    long n=ftell(f);assert(n>0);*len=(size_t)n;rewind(f);
    uint8_t *d=malloc(*len);assert(d&&fread(d,1,*len,f)==*len&&!fclose(f));return d;
}
static void build_panel(const char *split,int w,int warm){
    char path[512],stem[64];
    snprintf(path,sizeof path,"data/blood_%s.bin",split);
    snprintf(stem,sizeof stem,"%s%s.%d",warm?"warm":"",split,w);
    size_t len=0;uint8_t *b=read_pack(path,&len);
    Document *doc;int n=documents(b,len,&doc,0),num=0;
    Slice *rows=calloc(n,sizeof *rows);assert(rows);
    for(int i=0;i<n;i++){
        size_t begin=doc[i].body+128;
        if(begin+HORIZON+1>doc[i].end)continue;
        size_t at=begin+(doc[i].end-begin-HORIZON-1)/2;
        if(warm&&(at<begin+HORIZON||(!strcmp(split,"val")&&(i%3))))continue;
        rows[num++]=(Slice){i,0,at};
    }
    printf("block16 %s files=%d W=%d warm=%d threads=%d\n",stem,num,w,warm,omp_get_max_threads());
    double start=omp_get_wtime();int completed=0;
    #pragma omp parallel
    {
        CState *s=malloc(sizeof *s);assert(s);cstate_init(s,w);
        float *z=malloc(NLOG*4);assert(z);
        #pragma omp for schedule(dynamic,1)
        for(int i=0;i<num;i++){
            char dest[512],tmp[560];
            snprintf(dest,sizeof dest,"runs/v8/v7/%s.%04d.f32",stem,rows[i].id);
            struct stat st;
            if(!stat(dest,&st)){assert(st.st_size==NLOG*sizeof(float));continue;}
            assert(errno==ENOENT);
            const uint8_t *x=b+rows[i].offset;
            cstate_reset(s,&backbone,1);
            if(warm)for(int j=0;j<HORIZON;j+=BN)block16(&backbone,s,x-HORIZON+j,z);
            for(int j=0;j<HORIZON;j+=BN)block16(&backbone,s,x+j,z+j*CVOC);
            assert(s->pos==(1+warm)*HORIZON);
            for(int j=0;j<NLOG;j++)assert(isfinite(z[j]));
            snprintf(tmp,sizeof tmp,"%s.tmp.%ld",dest,(long)getpid());
            FILE *o=fopen(tmp,"wbx");assert(o&&fwrite(z,4,NLOG,o)==NLOG&&!fclose(o));
            assert(!link(tmp,dest)&&!unlink(tmp));
            #pragma omp critical
            {
                if(!(++completed%32))printf("  wrote %d new in %.2f s\n",completed,omp_get_wtime()-start);
            }
        }
        cstate_free(s);free(s);free(z);
    }
    snprintf(path,sizeof path,"runs/v8/v7/%s.csv",stem);
    char tmp[560];snprintf(tmp,sizeof tmp,"%s.tmp.%ld",path,(long)getpid());
    FILE *idx=fopen(tmp,"wx");assert(idx);fputs("file,offset,n\n",idx);
    for(int j=0;j<num;j++)fprintf(idx,"%d,%zu,%d\n",rows[j].id,rows[j].offset,HORIZON);
    assert(!fclose(idx));
    if(!access(path,F_OK)){
        FILE *a=fopen(path,"rb"),*c=fopen(tmp,"rb");assert(a&&c);
        int v;while((v=fgetc(a))!=EOF)assert(v==fgetc(c));
        assert(fgetc(c)==EOF&&!fclose(a)&&!fclose(c)&&!unlink(tmp));
    }else assert(!rename(tmp,path));
    double sec=omp_get_wtime()-start;
    printf("  %s written %d reused %d time %.3f s batch %.1f input B/s\n",stem,completed,num-completed,sec,
           (double)completed*HORIZON*(1+warm)/sec);
    free(rows);free(doc);free(b);
}
int main(int argc,char **argv){
    if(argc!=4)return 1;
    setvbuf(stdout,NULL,_IOLBF,0);
    int w=atoi(argv[2]);int warm=!strcmp(argv[3],"warm");
    assert(!strcmp(argv[1],"test")||!strcmp(argv[1],"val"));
    assert(w==1024||w==4096);assert(warm||!strcmp(argv[3],"cold"));
    cmodel_load(&backbone,"ckpts/blood_v7_6l_4k.bin");
    build_panel(argv[1],w,warm);cmodel_free(&backbone);return 0;
}

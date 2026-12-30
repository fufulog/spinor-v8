// Maximum whole-KiB program inside the physical wide-core FP16 file budget.
#define PM_LIB
#include "compile.c"
int main(int argc,char **argv){
    if(argc!=2)return 2;
    size_t bytes=215*1024;
    assert(bytes+6706*2<=117002*2 && bytes+1024+6706*2>117002*2);
    uint8_t *b=malloc(FIT8*STEP_BYTES);assert(b);
    FILE *f=fopen("runs/v8/data/train.bin","rb");assert(f);
    assert(fread(b,STEP_BYTES,FIT8,f)==FIT8&&!fclose(f));
    for(int fold=0;fold<3;fold++){
        int n=fold==2?FIT8:FIT8/2;Obs8 *obs=sorted(b+(fold==1?n*STEP_BYTES:0),n);
        Program *p=compile8(obs,n*128,bytes,8);
        char path[512];snprintf(path,sizeof path,"%s/f%d.215.pm",argv[1],fold);
        f=fopen(path,"wbx");assert(f&&fwrite(p,1,bytes,f)==bytes&&!fclose(f));
        printf("fold=%d records=%d rows=%u bytes=%zu\n",fold,n,p->rows,bytes);
        free(p);free(obs);
    }
    free(b);
}

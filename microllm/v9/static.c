// Same 64 KiB selection rule as in V8, compiled on exactly the expanded rows.
#define PM_LIB
#include "compile.c"
int main(void){
    const size_t rows=128000,bytes=65536;
    FILE *f=fopen("runs/v9/expanded.bin","rb");
    uint8_t *x=malloc(rows*129);
    assert(f&&x&&fread(x,129,rows,f)==rows&&fgetc(f)==EOF&&!fclose(f));
    double t=omp_get_wtime();
    Obs8 *a=sorted(x,rows);free(x);
    Program *p=compile8(a,rows*128,bytes,8);
    free(a);
    char *out="runs/v9/model/expanded.pm";
    f=fopen(out,"wbx");assert(f&&fwrite(p,bytes,1,f)==1&&!fclose(f));
    Program *u=pload(out);assert(!memcmp(u,p,bytes));free(u);
    printf("rows=%zu entries=%d bytes=%zu sec=%.3f\n",rows,p->rows,bytes,omp_get_wtime()-t);
    free(p);
}

#include "model.h"
static void load(const char *stem,const Model *m,float *w){
    char path[256];snprintf(path,sizeof path,"%s.f16",stem);
    FILE *f=fopen(path,"rb");assert(f);
    for(size_t i=0;i<m->np;i++){
        _Float16 v;assert(fread(&v,2,1,f)==1&&isfinite((float)v));w[i]=(float)v;
    }
    assert(fgetc(f)==EOF&&!fclose(f));
}
int main(int argc,char **argv){
    if(argc!=7||strcmp(argv[1],"small")||atoi(argv[3])!=215||atoi(argv[4])!=100)return 1;
    char path[512];int seed=atoi(argv[2]);
    Model sm=config("small"),lg=config("wide");
    Program *a=load_mem(2,64),*b=load_mem(2,215);
    float *p=malloc(4*sm.np),*q=malloc(4*sm.np),*w=malloc(4*lg.np);assert(p&&q&&w);
    load(argv[6],&sm,p);
    snprintf(path,sizeof path,"runs/v8/train/small_%d_64_100",seed);load(path,&sm,q);
    snprintf(path,sizeof path,"runs/v8/train/wide_%d_0_0",seed);load(path,&lg,w);
    size_t size;uint8_t *x=load_file("runs/v8/challenge.bin",&size);assert(size==1024*STRIDE);
    double (*r)[5]=calloc(1024,sizeof *r);assert(r);
    #pragma omp parallel for schedule(dynamic,4)
    for(int i=0;i<1024;i++){
        Workspace ws;const uint8_t *v=x+i*STRIDE;
        r[i][0]=run_one(&lg,w,NULL,&ws,v,NULL,NULL);
        r[i][1]=run_one(&sm,p,NULL,&ws,v,b,NULL);
        r[i][2]=run_one(&sm,q,NULL,&ws,v,a,NULL);
        r[i][3]=run_one(&sm,q,NULL,&ws,v,b,NULL);
        uint64_t h=0;
        for(int j=0;j<LENGTH;j++){
            h=push8(h,v[j]);Correction c;pread8(b,h,&c);
            int y=v[j+1];double z=0;
            for(int k=0;k<c.n;k++)if(c.index[k]==y)z=c.boost[k];
            r[i][4]+=(-log(b->prior[y])-c.logA-z)/(M_LN2*LENGTH);
        }
    }
    snprintf(path,sizeof path,"%s.csv",argv[5]);FILE *f=fopen(path,"wx");assert(f);
    fputs("row,wide,joint215,joint64,swap,prior\n",f);
    double means[5]={0};
    for(int i=0;i<1024;i++){
        fprintf(f,"%d",i);
        for(int j=0;j<5;j++){assert(isfinite(r[i][j]));means[j]+=r[i][j]/1024;fprintf(f,",%.10f",r[i][j]);}
        fputs("\n",f);
    }
    assert(!fclose(f));
    printf("result %d wide %.6f joint215 %.6f joint64 %.6f swap %.6f prior %.6f\n",seed,means[0],means[1],means[2],means[3],means[4]);
    free(x);free(w);free(p);free(q);free(a);free(b);free(r);return 0;
}

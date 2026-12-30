// Size-matched trials. The same reader serves the trained and cold-swap cases.
#include "model.h"
#define main bridge_driver
#include "bridge.c"
#undef main
static void param(const char *stem,const Model *m,float *p,float *half){
    char path[512];snprintf(path,sizeof path,"%s.f32",stem);
    FILE *f=fopen(path,"rb");assert(f&&fread(p,4,m->np,f)==m->np&&fgetc(f)==EOF&&!fclose(f));
    snprintf(path,sizeof path,"%s.f16",stem);
    f=fopen(path,"rb");assert(f);
    for(size_t i=0;i<m->np;i++){
        _Float16 x;assert(fread(&x,sizeof x,1,f)==1);
        half[i]=(float)x;assert(half[i]==(float)(_Float16)p[i]);
    }
    assert(fgetc(f)==EOF&&!fclose(f));
}
static void evaluate_equal(const Model *m,const float *p,const float *half,const float *old,
                           const float *frozen16,const Program *mem,const Compiled *adapter,const char *stem,const char *split){
    int n;uint8_t *x=spans(split,&n);
    double (*r)[7]=calloc(n,sizeof *r);assert(r);
    #pragma omp parallel
    {
        float *z=malloc(LENGTH*256*4);assert(z);Workspace w;
        #pragma omp for schedule(dynamic,2)
        for(int i=0;i<n;i++){
            const uint8_t *v=x+i*STRIDE;
            r[i][0]=run_one(m,p,NULL,&w,v,mem,NULL);
            r[i][1]=run_one(m,half,NULL,&w,v,mem,NULL);
            r[i][2]=run_one(m,half,NULL,&w,v,NULL,NULL);
            r[i][3]=run_one(m,old,NULL,&w,v,mem,NULL);
            double q=0,post=0,odds=0,mix=0;
            run_one(m,frozen16,NULL,&w,v,NULL,z);
            uint64_t h=0;
            for(int t=0;t<LENGTH;t++){
                h=push8(h,v[t]);Correction c;
                pread8(mem,h,&c);
                int y=v[t+1];float b=0;
                for(int j=0;j<c.n;j++)if(c.index[j]==y)b=c.boost[j];
                q+=-log(mem->prior[y])-c.logA-b;
                double d[256];float *logits=z+t*256;
                double original=distribution(logits,y,d);
                readout(adapter,h,logits,0);
                double modified=distribution(logits,y,d);
                post+=modified;mix+=original-update_mix(&odds,original-modified);
            }
            r[i][4]=q/(LENGTH*M_LN2);r[i][5]=post/(LENGTH*M_LN2);r[i][6]=mix/(LENGTH*M_LN2);
        }
        free(z);
    }
    char path[512];snprintf(path,sizeof path,"%s.%s.csv",stem,split);
    FILE *f=fopen(path,"wx");assert(f);
    fputs("row,joint_f32,joint_f16,off_f16,swap_f16,q215,frozen_f16,safe_f16\n",f);
    double avg[7]={0};
    for(int i=0;i<n;i++){
        fprintf(f,"%d",i);for(int k=0;k<7;k++){avg[k]+=r[i][k]/n;fprintf(f,",%.10f",r[i][k]);}
        fputs("\n",f);
    }
    assert(!fclose(f));
    printf("result %s joint32 %.6f joint16 %.6f off %.6f swap %.6f prior %.6f frozen %.6f safe %.6f\n",split,
        avg[0],avg[1],avg[2],avg[3],avg[4],avg[5],avg[6]);
    free(x);free(r);
}
int main(int argc,char **argv){
    if(argc!=7||strcmp(argv[1],"small")||atoi(argv[3])!=215||atoi(argv[4])!=100)return 1;
    setvbuf(stdout,NULL,_IOLBF,0);
    Model m=config("small");Program *pm=load_mem(2,215);
    float *p=malloc(m.np*6*4);assert(p);
    float *p16=p+m.np,*old=p16+m.np,*o16=old+m.np,*no=o16+m.np,*n16=no+m.np;
    char path[512];int seed=atoi(argv[2]);
    param(argv[6],&m,p,p16);
    snprintf(path,sizeof path,"runs/v8/train/small_%d_64_100",seed);param(path,&m,old,o16);
    snprintf(path,sizeof path,"runs/v8/train/small_%d_0_0",seed);param(path,&m,no,n16);
    Lift a=lift(pm);Panel cv=frozen(&m,n16,"train");Bridges b=fit_bridges(cv,&a);release(cv);
    write_bridges(argv[5],&b,&a);
    snprintf(path,sizeof path,"%s.read8",argv[5]);Compiled *c=load_compiled(path);
    evaluate_equal(&m,p,p16,o16,n16,pm,c,argv[5],"val");
    evaluate_equal(&m,p,p16,o16,n16,pm,c,argv[5],"test");
    free(c);free(a.inc);free(p);free(pm);
}

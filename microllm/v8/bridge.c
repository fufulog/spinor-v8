// Fit and evaluate reversible suffix specialists with frozen CPU backbones.
#include "model.h"
#include "bridge_fit.h"
#include <errno.h>
static Panel frozen(const Model *a,const float *p,const char *split){
    int rows;uint8_t *b=spans(split,&rows);
    if(!strcmp(split,"train")){
        assert(rows==SPARE+FIT);rows=SPARE;memmove(b,b+FIT*STRIDE,SPARE*STRIDE);
    }
    float *z=malloc((size_t)rows*LENGTH*256*4);assert(z);
    #pragma omp parallel
    {
        Workspace *ws=calloc(1,sizeof *ws);assert(ws);
        #pragma omp for schedule(dynamic,1)
        for(int j=0;j<rows;j++)
            run_one(a,p,NULL,ws,b+j*STRIDE,NULL,z+(size_t)j*LENGTH*256);
        free(ws);
    }
    return (Panel){LENGTH,rows,b,z};
}
static void release(Panel a){free((void*)a.x);free((void*)a.z);}
static inline double loss_logit(const double *z,int y){
    double mx=z[0];for(int i=1;i<256;i++)if(z[i]>mx)mx=z[i];
    double sum=0;for(int i=0;i<256;i++)sum+=exp(z[i]-mx);
    return mx-z[y]+log(sum);
}
enum { BASE, CAL, ORDER, COMPLETE, PACKED, SAFE, BAD, BADSAFE, NC };
typedef struct {double bits[NC],drift,quant_bound,identity;} BridgeResult;
static void assess(const Panel *b,const Lift *a,const Bridges *r,const Compiled *c,int j,BridgeResult *s){
    const uint8_t *x=b->x+j*(b->length+1);
    uint64_t h=0;double safe=0,bad=0;
    for(int t=0;t<b->length;t++){
        const float *z=b->z+((size_t)j*b->length+t)*256;
        int y=x[t+1];h=push8(h,x[t]);Sparse f;sparse_features(a,h,&f);
        float zp[256],zm[256],original[256]={0};Correction orig;
        double cal[256],row[256],tot[256],pr[256],loss[NC]={0};
        pread8(a->p,h,&orig);papply(&orig,original,1,0);
        for(int i=0;i<256;i++){
            cal[i]=z[i]*(1+r->cal[0])+a->logq0[i]*r->cal[1];
            row[i]=zp[i]=zm[i]=z[i];
            tot[i]=z[i]*(1+r->both[0])+a->logq0[i]*r->both[1];
        }
        assert(orig.n==f.n);
        for(int i=0;i<f.n;i++){
            int id=f.y[i];
            double exact=0;for(int d=0;d<8;d++)exact+=f.v[i][d];
            s->identity=fmax(s->identity,fabs(original[id]-exact));
            row[id]+=transform(&f,i,r->rows);
            tot[id]+=transform(&f,i,r->both);
        }
        readout(c,h,zp,0);readout(c,h,zm,0x5a);
        double lo=INFINITY,hi=-INFINITY;
        for(int i=0;i<256;i++){
            lo=fmin(lo,zp[i]-tot[i]);hi=fmax(hi,zp[i]-tot[i]);
            s->drift=fmax(s->drift,fabs(zp[i]-tot[i]));
        }
        // For logits perturbed by d, log Z changes by a value in [min d,max d].
        s->quant_bound=fmax(s->quant_bound,(hi-lo)/M_LN2);
        loss[BASE]=distribution(z,y,pr);
        loss[CAL]=loss_logit(cal,y);
        loss[ORDER]=loss_logit(row,y);
        loss[COMPLETE]=loss_logit(tot,y);
        loss[PACKED]=distribution(zp,y,pr);
        loss[BAD]=distribution(zm,y,pr);
        loss[SAFE]=loss[BASE]-update_mix(&safe,loss[BASE]-loss[PACKED]);
        loss[BADSAFE]=loss[BASE]-update_mix(&bad,loss[BASE]-loss[BAD]);
        assert(fabs(loss[COMPLETE]-loss[PACKED])<=(hi-lo)+1e-9);
        for(int k=0;k<NC;k++)s->bits[k]+=loss[k]/M_LN2;
    }
    assert(s->identity<1e-5);
    assert(s->bits[SAFE]<=fmin(s->bits[PACKED],s->bits[BASE])+1.0000001);
    assert(s->bits[BADSAFE]<=fmin(s->bits[BAD],s->bits[BASE])+1.0000001);
    for(int i=0;i<NC;i++)s->bits[i]/=b->length;
}
static void measure(const Panel *d,const Lift *a,const Bridges *r,const char *prefix,const char *split){
    char path[512];snprintf(path,sizeof path,"%s.read8",prefix);Compiled *c=load_compiled(path);
    BridgeResult *res=calloc(d->rows,sizeof *res);assert(res);
    #pragma omp parallel for schedule(dynamic,2)
    for(int j=0;j<d->rows;j++)assess(d,a,r,c,j,res+j);
    snprintf(path,sizeof path,"%s.%s.csv",prefix,split);
    FILE *out=fopen(path,"wx");assert(out);
    fputs("row,core,calibration,orders,continuous,compiled,mix,wrong,wrong_mix,drift,bound,identity\n",out);
    double avg[NC]={0},drift=0;
    for(int j=0;j<d->rows;j++){
        fprintf(out,"%d",j);
        for(int k=0;k<NC;k++){double val=res[j].bits[k];avg[k]+=val/d->rows;fprintf(out,",%.10f",val);}
        fprintf(out,",%.8g,%.8g,%.8g\n",res[j].drift,res[j].quant_bound,res[j].identity);
        drift=fmax(drift,res[j].drift);
    }
    assert(!fclose(out));free(res);free(c);
    printf("result %s core %.7f ctrl %.7f orders %.7f cont %.7f packed %.7f mix %.7f wrong %.7f wrong_mix %.7f drift %.5g\n",
           split,avg[0],avg[1],avg[2],avg[3],avg[4],avg[5],avg[6],avg[7],drift);
}
int main(int argc,char **argv){
    if(argc!=7){fprintf(stderr,"bridge MODEL SEED BUDGET PCT OUT CHECKPOINT\n");return 1;}
    setvbuf(stdout,NULL,_IOLBF,0);
    Model m=config(argv[1]);int kib=atoi(argv[3]);assert(!kib);
    char path[512];snprintf(path,sizeof path,"%s.f32",argv[6]);
    FILE *file=fopen(path,"rb");float *p=malloc(m.np*4);
    assert(file&&p&&fread(p,4,m.np,file)==m.np&&fgetc(file)==EOF&&!fclose(file));
    assert(p[m.gate]==0);
    Program *pm=load_mem(2,64);
    Lift a=lift(pm);
    double t0=now_s();
    Panel cv=frozen(&m,p,"train");
    Bridges b=fit_bridges(cv,&a);release(cv);
    write_bridges(argv[5],&b,&a);
    printf("calibration %.2f s\n",now_s()-t0);
    Panel va=frozen(&m,p,"val");measure(&va,&a,&b,argv[5],"val");release(va);
    Panel te=frozen(&m,p,"test");measure(&te,&a,&b,argv[5],"test");release(te);
    free(a.inc);free(pm);free(p);printf("total %.3f s\n",now_s()-t0);
}

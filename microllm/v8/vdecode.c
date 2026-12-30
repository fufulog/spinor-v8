#include "vstream.h"
#include <unistd.h>
typedef struct {const char *name,*family,*weights,*expert;int raw;} Variant;
static const Variant variants[]={
    {"r8","r8","r8_42_0_0",NULL,0},
    {"r8bus","r8bus","r8bus_42_0_0",NULL,0},
    {"r8bus_joint","r8bus","r8bus_42_64_100","runs/v8/memory/f2.64.pm",1},
    {"r8bus_read","r8bus","r8bus_42_0_0","runs/v8/bridge/r8bus_42_0_0.read8",0},
    {"r4bus","r4bus","r4bus_42_0_0",NULL,0}
};
typedef struct {float *p;VCore core;VStream *s;Compiled *c;Program *pm;} Engine8;
static int choose8(const float z[256]){
    int y=0;for(int j=1;j<256;j++)if(z[j]>z[y])y=j;return y;
}
static int open_engine(Engine8 *e,const Variant *v){
    Model m=config(v->family);char path[512];snprintf(path,sizeof path,"runs/v8/train/%s.f16",v->weights);
    if(access(path,R_OK)||(v->expert&&access(v->expert,R_OK)))return 0;
    FILE *f=fopen(path,"rb");assert(f);
    *e=(Engine8){0};e->p=malloc(m.np*4);assert(e->p);
    for(size_t i=0;i<m.np;i++){
        _Float16 a;assert(fread(&a,2,1,f)==1&&isfinite((float)a));e->p[i]=(float)a;
    }
    assert(fgetc(f)==EOF&&!fclose(f));
    if(v->expert){if(v->raw)e->pm=pload(v->expert);else e->c=load_compiled(v->expert);}
    init_vcore(&e->core,&m,e->p);e->s=new_vstream(&e->core);
    return 1;
}
static void close_engine(Engine8 *e){
    free(e->p);free(e->core.p);free(e->c);free(e->pm);free_vstream(e->s);
}
static void decode8(Engine8 *e,uint8_t x,float *z){
    v_step(&e->core,e->s,x,z);
    if(e->c)readout(e->c,e->s->history,z,0);
    if(e->pm){
        Correction d;pread8(e->pm,e->s->history,&d);
        papply(&d,z,e->p[e->core.model.gate],0);
    }
}
static void verify_engine(Engine8 *e,const Variant *v,const uint8_t *x,int rows){
    Workspace *ws=calloc(1,sizeof *ws);float *truth=malloc(VT*256*4);assert(ws&&truth);
    int count=0,matches=0;double max=0,bits=0,ref=0;
    for(int i=0;i<32;i++){
        const uint8_t *a=x+(rows*i/32)*STRIDE;
        run_one(&e->core.model,e->p,NULL,ws,a,e->pm,truth);vstream_reset(e->s,&e->core);
        uint64_t h=0;
        for(int t=0;t<VT;t++){
            float z[256];decode8(e,a[t],z);h=push8(h,a[t]);
            float *g=truth+t*256;
            if(e->c)readout(e->c,h,g,0);
            for(int j=0;j<256;j++){assert(isfinite(z[j]));max=fmax(max,fabs(z[j]-g[j]));}
            matches+=choose8(z)==choose8(g);count++;
            double pr[256];bits+=distribution(z,a[t+1],pr);ref+=distribution(g,a[t+1],pr);
        }
    }
    printf("verify %-12s N=%d ref %.8f stream %.8f max %.6g top1 %d/%d state %zu\n",v->name,count,
           ref/(count*M_LN2),bits/(count*M_LN2),max,matches,count,
           sizeof(VStream)+(e->s->ridge?sizeof(Ridge8):0));
    assert(max<.001&&matches>=count-2&&fabs(ref-bits)/(count*M_LN2)<1e-5);
    free(ws);free(truth);
}
// Independent long-rollout check. Reconstruct G and B from the actual causal
// writes and solve G*u=e_j in double without reusing P or A from the decoder.
static void verify_ridge(Engine8 *e,const uint8_t *x,int n){
    typedef double Matrix[VDH][VDH];
    Matrix Gr[VH]={0},Gi[VH]={0},Br[VH]={0},Bi[VH]={0};
    vstream_reset(e->s,&e->core);float z[256];
    const VLayout *m=&e->core.model.m;
    for(int h=0;h<VH;h++)for(int i=0;i<VDH;i++)Gr[h][i][i]=.5+softplusf(e->p[m->rd_rl+h]);
    for(int t=0;t<=n;t++){
        decode8(e,x[t],z);
        if(t==n&&!(t&15))break;
        for(int h=0;h<VH;h++){
            const C16 *k=&e->s->ridge->pending[h][t&15];
            for(int i=0;i<VDH;i++){
                int d=x[t+1]*VD+h*VDH+i;
                double a=e->p[m->emb_r+d],b=e->p[m->emb_i+d];
                for(int j=0;j<VDH;j++){
                    Gr[h][i][j]+=(double)k->r[i]*k->r[j]+(double)k->i[i]*k->i[j];
                    Gi[h][i][j]+=(double)k->i[i]*k->r[j]-(double)k->r[i]*k->i[j];
                    Br[h][i][j]+=a*k->r[j]+b*k->i[j];
                    Bi[h][i][j]+=b*k->r[j]-a*k->i[j];
                }
            }
        }
    }
    double p2=0,a2=0,ep=0,ea=0;
    for(int h=0;h<VH;h++){
        Matrix lr,li;chol_f(VDH,Gr[h],Gi[h],lr,li);
        for(int col=0;col<VDH;col++){
            double b[VDH]={0},imag[VDH]={0},pr[VDH],pi[VDH];b[col]=1;
            chol_s(VDH,lr,li,b,imag,pr,pi);
            const RidgeMatrix *P=&e->s->ridge->P[h],*A=&e->s->ridge->A[h];
            for(int i=0;i<VDH;i++){
                double ar=0,ai=0;
                for(int j=0;j<VDH;j++){
                    ar+=Br[h][i][j]*pr[j]-Bi[h][i][j]*pi[j];
                    ai+=Br[h][i][j]*pi[j]+Bi[h][i][j]*pr[j];
                }
                p2+=pr[i]*pr[i]+pi[i]*pi[i];a2+=ar*ar+ai*ai;
                ep+=pow(P->r[i][col]-pr[i],2)+pow(P->i[i][col]-pi[i],2);
                ea+=pow(A->r[i][col]-ar,2)+pow(A->i[i][col]-ai,2);
            }
        }
    }
    printf("RLS after %d writes, %zu-bit P relative Frobenius %.6g A %.6g\n",n,sizeof(RP)*8,sqrt(ep/p2),sqrt(ea/a2));
    assert(sqrt(ep/p2)<1e-3&&sqrt(ea/a2)<1e-3);
}
static double rollout(Engine8 *e,const uint8_t *prefix,uint8_t *out,int N,int categorical,uint64_t seed){
    vstream_reset(e->s,&e->core);
    float z[256];for(int j=0;j<VT-1;j++)v_step(&e->core,e->s,prefix[j],z);
    Rng rng={seed};uint8_t tok=prefix[VT-1];
    double t0=now_s();
    for(int t=0;t<N;t++){
        decode8(e,tok,z);
        if(!categorical)tok=choose8(z);
        else{
            double pr[256];distribution(z,0,pr);
            double u=(rng_u64(&rng)>>11)*0x1p-53;
            int v=0;for(;v<255;v++){u-=pr[v];if(u<0)break;}tok=v;
        }
        out[t]=tok;
    }
    return now_s()-t0;
}
int main(int argc,char **argv){
    setvbuf(stdout,NULL,_IOLBF,0);
    if(argc!=2&&argc!=4)return 1;
    int count=sizeof variants/sizeof *variants;
    int rows;uint8_t *x=spans("val",&rows);
    if(!strcmp(argv[1],"check")){
        for(int k=0;k<count;k++){
            Engine8 e;if(!open_engine(&e,variants+k)){printf("pending %s\n",variants[k].name);continue;}
            verify_engine(&e,variants+k,x,rows);
            if(k==1){verify_ridge(&e,x,128);verify_ridge(&e,x,4096);verify_ridge(&e,x,32768);}
            close_engine(&e);
        }
    }else if(!strcmp(argv[1],"bench")&&argc==4){
        int N=atoi(argv[2]),repeats=atoi(argv[3]);assert(N>=512&&N<1000000&&repeats>0&&repeats<50);
        uint8_t *buf=malloc(N);assert(buf);
        puts("case,mode,round,bytes,seconds,bytes_per_sec,distinct,stream_id,stream_state,checkpoint_bytes,memory_bytes");
        for(int r=0;r<repeats;r++)for(int j=0;j<count;j++){
            int k=(j+2*r)%count;Engine8 e;if(!open_engine(&e,variants+k))continue;
            for(int m=0;m<2;m++){
                int cat=(m+r)%2;const uint8_t *prefix=x+((37+97*r)%rows)*STRIDE;
                rollout(&e,prefix,buf,512,cat,1337);
                double sec=rollout(&e,prefix,buf,N,cat,1337+r);
                uint8_t seen[256]={0};int unique=0;uint64_t state=1;
                for(int t=0;t<N;t++){state=pmix(state+buf[t]);unique+=!seen[buf[t]];seen[buf[t]]=1;}
                printf("%s,%s,%d,%d,%.8f,%.2f,%d,%016llx,%zu,%zu,%zu\n",variants[k].name,cat?"categorical":"greedy",r,N,sec,
                    N/sec,unique,(unsigned long long)state,sizeof(VStream)+(e.s->ridge?sizeof(Ridge8):0),
                    e.core.model.np*2,e.c?psize(e.c->buckets):e.pm?psize(e.pm->buckets):0);
            }
            close_engine(&e);
        }
        free(buf);
    }else return 1;
    free(x);return 0;
}

#define PM_LIB
#include "compile.c"
// Independent dense recursion for readout and calibration checks.
static void dense(const Program *p,uint64_t h,double q[256]){
    for(int i=0;i<256;i++)q[i]=p->prior[i];
    uint64_t mask=0;
    for(unsigned d=1;d<=p->order;d++){
        mask=(mask<<8)|255;
        if(!(h>>((d-1)*8)))break;
        const Row8 *r=plookup(p,h&mask);if(!r)continue;
        int z=256;for(int j=0;j<4;j++)z-=r->mass[j];
        for(int i=0;i<256;i++)q[i]*=z/256.;
        for(int a=0;a<4;a++)q[r->label[a]]+=r->mass[a]/256.;
    }
}
static void check_one(const Program *p,uint64_t h,double *maxlog,double *maxsum){
    Correction c;pread8(p,h,&c);
    assert(c.n<=PM_MAX&&c.n>=0&&c.depth<=PM_ORDER&&c.matched<=c.depth);
    double q[256];dense(p,h,q);float rel[256]={0};
    papply(&c,rel,1,0);
    double sum=0;
    for(int v=0;v<256;v++){
        double l=log(p->prior[v])+c.logA+rel[v];
        *maxlog=fmax(*maxlog,fabs(l-log(q[v])));
        sum+=exp(l);
    }
    *maxsum=fmax(*maxsum,fabs(sum-1));
}
int main(void){
    double me=0,ms=0;
    FILE *f=fopen("runs/v8/data/train.bin","rb");assert(f);
    uint8_t *b=malloc(16000*129);assert(b&&fread(b,129,16000,f)==16000);fclose(f);
    for(int k=64;k<=1024;k*=4){
        char path[128];snprintf(path,sizeof path,"runs/v8/memory/f2.%d.pm",k);
        Program *p=pload(path);assert(psize(p->buckets)==k*1024u&&p->records==16000&&p->symbols==2048000);
        assert(!valid_program(p,k*1024-1));
        uint64_t h=0;
        for(int t=0;t<4096;t++){
            h=push8(h,t%129?b[t]:0);
            check_one(p,h,&me,&ms);
        }
        check_one(p,0,&me,&ms);
        for(unsigned i=0;i<PM_WAYS*p->buckets;i++)if(p->row[i].key&&!(i%13))check_one(p,p->row[i].key,&me,&ms);
        unsigned idx=0;while(!p->row[idx].key)idx++;
        memset(p->row[idx].mass,255,sizeof p->row[idx].mass);
        assert(!valid_program(p,k*1024));free(p);
    }
    Obs8 *s=sorted(b,16000);Program *p=compile8(s,16000*128,65536,8);
    Program *copy=pload("runs/v8/memory/f2.64.pm");
    assert(!memcmp(p,copy,65536));
    // Perturb the order of entire training documents. Compilation must depend
    // only on counts. Ties must be resolved independent of encounter order.
    for(int i=0;i<8000*129;i++){
        uint8_t v=b[i];b[i]=b[i+8000*129];b[i+8000*129]=v;
    }
    free(s);s=sorted(b,16000);
    Program *reverse=compile8(s,16000*128,65536,8);
    int changes=0;for(unsigned i=0;i<p->buckets*4;i++)changes+=!!memcmp(p->row+i,reverse->row+i,sizeof(Row8));
    printf("max abs log error %.3g sum error %.3g shuffled compiler rows changed %d\n",me,ms,changes);
    assert(!changes&&me<5e-6&&ms<3e-6);
    free(copy);free(reverse);free(p);free(s);free(b);
    return 0;
}

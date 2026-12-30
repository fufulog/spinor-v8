// Compile twice, with/without a port. Compare stages before a long replay.
#ifdef ORIGINAL
#define SPIN4_LIB
#include "spin4_blood.c"
#else
#include "port.h"
#endif
static void dump(const float *p, size_t n) {assert(fwrite(p,4,n,stdout)==n);}
int main(int argc,char **argv){
    int seed=argc<2?42:atoi(argv[1]),n;
    SModel m=make_smodel("r8bus_spin4_kr");
    uint8_t *tr=load_spans("train",&n);
    float *p=calloc(m.np,4),*g=calloc(m.np,4),*v=calloc(m.np,4),*mom=calloc(m.np,4);
    float *z=malloc(256*LENGTH*4);
    VScratch *ws=calloc(1,sizeof *ws);
    assert(v&&g&&p&&ws&&z&&mom&&tr);
    init_smodel(&m,p,seed);
    dump(p,m.np);
    for(int j=0;j<2;j++){
        eval_seq(&m,p,g,ws,tr+STRIDE*j,z);
        dump(z,256*LENGTH);
        dump(g,m.np);
        adamw(p,g,mom,v,m.np,0.003f,j+1);
        dump(p,m.np);
    }
    free(p);free(tr);free(z);free(v);free(mom);free(g);free(ws);
}

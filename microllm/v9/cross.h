// Each optimizer row receives only the opposite 64k-row archive.
// Base pointer, fold assignments and readout are immutable during fitting.
#pragma once
#include "cascade.h"
static const uint8_t *training_start9;
static Index9 half9[2];
static Param9 teacher9;
static double coupling9;
static int verify_fold9;
static int bank_for9(const uint8_t *row){
    if(verify_fold9)return 1;
    uintptr_t ptr=(uintptr_t)row,start=(uintptr_t)training_start9;
    assert(start && ptr>=start && ptr<start+129*128000 && (ptr-start)%129==0);
    return ptr<start+129*64000?1:0;
}
static inline double cross_loss9(const uint8_t *x,const double *p,double *credit){
    const Index9 *a=half9+bank_for9(x);
    const Scheme9 plan={{EVERY,EVERY},LIVE};
    Example9 g=example9(x,a,plan);
    Flow9 *flow=credit?malloc((g.n+1)*sizeof *flow):NULL;
    assert(!credit||flow);
    double loss=flow9(&g,p,&teacher9,flow,NULL,NULL);
    if(credit){
        Grad9 stats={0};backward9(&g,p,&teacher9,flow,&stats,credit);
    }
    free(flow);free(g.edge);return loss;
}

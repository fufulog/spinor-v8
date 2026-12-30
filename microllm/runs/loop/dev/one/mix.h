#ifndef SPINOR_LOOP_MIX_H
#define SPINOR_LOOP_MIX_H
#include "program.h"
enum { L_WIDTH=96,L_SELECT=5,L_CONTEXTS=1+256+256+256+256,L_COMPLETE=(1<<L_H)-1 };
typedef struct {
    unsigned mask,steps;
    float fixed;
    float w[L_CONTEXTS][L_WIDTH];
} LReadout;
typedef struct {
    unsigned id[L_SELECT];
    float x[L_WIDTH],error;
} LInput;
typedef struct {
    double before,after;
} LScore;
void loop_init(LReadout *net,unsigned mask,unsigned steps,float fixed);
int loop_save(const LReadout *net,const char *file);
int loop_load(LReadout *net,const char *file);
double loop_node(const LReadout *net,const LQuery *q,unsigned node,unsigned k,double base,LInput *p);
LScore loop_score(LReadout *net,const LQuery *q,const float base[8],uint8_t y,float rate);
void loop_predict(const LReadout *net,const LQuery *q,const double base[256],double out[256]);
#endif

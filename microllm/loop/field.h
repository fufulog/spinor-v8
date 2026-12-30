#ifndef SPINOR_LOOP_FIELD_H
#define SPINOR_LOOP_FIELD_H
#include "phase.h"
enum { PF_CAP=2048,PF_H=3,PF_K=16,PF_WIDTH=64,PF_ONLY=7 };
typedef struct {
    uint16_t fidelity;
    uint8_t label,belief;
} PRow;
typedef struct {
    PKey mid,top;
    uint8_t y,guess;
} PSaved;
typedef struct {
    PSaved row[PF_CAP];
    uint32_t n;
} PMemory;
typedef struct {
    PRow nb[PF_H][PF_K];
    uint8_t choice[P_CHOICES];
    float lp[P_CHOICES],entropy,collision;
} PQuery;
typedef struct {
    const PQuery *q;
    float w[PF_H][PF_K],normalizer[PF_H],initial[PF_H];
    float prob[P_CHOICES];
    unsigned layers,style;
} PRead;
void field_reset(PMemory *m);
void field_store(PMemory *m,const PState *state,uint8_t y);
unsigned field_fidelity(const PKey *q,const PKey *k);
void field_query(const PMemory *m,const PState *s,PQuery *q);
void field_prepare(const PQuery *q,unsigned layers,unsigned style,PRead *v);
void field_features(const PRead *v,unsigned start,unsigned half,float anchor,float x[PF_WIDTH]);
#endif

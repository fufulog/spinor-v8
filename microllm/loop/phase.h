#ifndef SPINOR_LOOP_PHASE_H
#define SPINOR_LOOP_PHASE_H
#include <stdint.h>
enum { P_COMPLEX=128,P_CHOICES=8 };
// QPSK coding of 128 projected complex coordinates.
typedef struct { uint64_t r[2],i[2]; } PKey;
typedef struct {
    PKey mid,top;
    uint8_t choice[P_CHOICES];
    float lp[P_CHOICES],entropy,collision;
} PState;
void phase_encode(PState *out,int dim,const float *ar,const float *ai,
                  const float *br,const float *bi,const float *logits);
#endif

#ifndef SPINOR_LOOP_DECODE_H
#define SPINOR_LOOP_DECODE_H
#include "../daughter/daughter.h"
#include "../written/machine.h"
#include "mix.h"

typedef struct {
    const Daughter *d;
    const DaughterMemory *dm;
    const WModel *w;
    const WMemory *wm;
    const Corpus *corpus;
    const CState *cs;
    const LReadout *loop;
    const LQuery *q;
    const PQuery *phase;
} Decoder;
typedef struct {
    unsigned byte,nodes;
    double mass,shift;
} Best;
// With out=NULL descend only into subtrees that could win. With a buffer
// visit every leaf and return its unmodified probability, for sampling.
Best decode(const Decoder *d,const float logits[256],const uint8_t *generated,
            int count,float penalty,double out[256]);
#endif

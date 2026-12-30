// A private direct-mapped cache. Only the histogram is reusable. The copy
// weight, next coefficients and posterior must be recomputed on every visit.
#pragma once
enum { SLOTS10=1024 };
typedef struct {
    Span9 key[SLOTS10];
    HotRow9 row[SLOTS10];
} Hist10;

static inline const HotRow9 *lookup10(Hist10 *cache,const Index9 *p,Match9 m){
    // Both endpoints and the immutable bank identify the offered labels.
    // The caller clears the directory on binding change.
    const Span9 a=m.interval;
    uint32_t slot=((a.l*2654435761u)^(a.r*0x9e3779b9u>>8))&(SLOTS10-1);
    HotRow9 *r=cache->row+slot;
    if(cache->key[slot].l!=a.l || cache->key[slot].r!=a.r){
        Offers o;fm_offers(p,m,&o);
        r->winner=o.winner;r->n=o.distinct;
        int n=0;
        for(int y=0;y<256;y++){
            r->count[y]=(uint32_t)o.w[y];
            if(o.distinct<=32&&r->count[y])r->label[n++]=(uint8_t)y;
        }
        cache->key[slot]=a;
    }
    return r;
}

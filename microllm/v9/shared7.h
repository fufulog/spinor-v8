// Use the already allocated V7 file and live indices for the exact union.
// The file is a prefilled immutable prefix <= 65536. The live segment grows
// to 4096. No new byte or offset storage. This code needs no corpus peek.
#pragma once
#include "cursor.h"
#include "associative.h"

static inline uint8_t both_byte(const Bank64 *a, const Working *b, int k) {
    return k<(int)a->used?a->text[k]:b->mem.text[k-(int)a->used];
}
static inline void both_try(const Bank64 *a,const Working *b,int t,int j,Offers *out){
    if(j+1<out->length) return;
    if(out->length>1&&both_byte(a,b,j+1-out->length)!=both_byte(a,b,t+1-out->length))return;
    int l=0;while(l<=j && both_byte(a,b,j-l)==both_byte(a,b,t-l))l++;
    if(l)offer(out,l,both_byte(a,b,j+1),1.,1);
}
static inline void shared7_offers(const Bank64 *a,const Working *b,Offers *out) {
    assert(a->used<=RM_H && b->used>=1 && b->used<=HISTORY);
    const int start=a->used;
    const int t=start+(int)b->used-1;
    clear_offers(out);
    if(t>=4){
        uint8_t x=both_byte(a,b,t-3),y=both_byte(a,b,t-2),z=both_byte(a,b,t-1),w=both_byte(a,b,t);
        // Include every matching key. The old reader's 64-candidate cutoff
        // applies only to that reader, and a hash hit needs full verification.
        uint32_t ptr=b->mem.head[slot4(x,y,z,w)];
        while(ptr>=4){
            both_try(a,b,t,start+(int)ptr-1,out);
            uint32_t d=b->mem.previous[ptr-1];
            if(!d)break;
            assert(d<ptr);ptr-=d;
        }
        // The last file byte has an observed successor only in the live
        // segment. The next three keys straddle the split.
        for(int j=t-1<start+2?t-1:start+2;j>=start-1 && j>=0;j--)
            both_try(a,b,t,j,out);
        ptr=a->head[b64_slot(x,y,z,w)];
        while(ptr>=4){
            if((int)ptr<out->length)break;
            both_try(a,b,t,(int)ptr-1,out);
            uint32_t d=a->prev[ptr-1];if(!d)break;
            assert(d<ptr);ptr-=d;
        }
        if(out->length>=4)return;
        clear_offers(out);
    }
    // No four-byte match. A linear scan is sufficient and reuses the
    // original byte storage. Process in descending position for tie parity.
    uint8_t last=both_byte(a,b,t);
    for(int j=t-1;j>=0;j--) if(both_byte(a,b,j)==last)both_try(a,b,t,j,out);
}

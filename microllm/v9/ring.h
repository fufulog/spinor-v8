// Longest suffix on an already populated power-of-two ring. The extension
// count excludes exactly the matching keys touching a byte about to expire.
#pragma once
#include "cursor.h"
static inline void ring_offers(Offers *a,const uint8_t *text,int width,uint64_t pos){
    assert(pos && width>0 && !(width&(width-1)));
    clear_offers(a);
    const int mask=width-1;
    const int t=(int)((pos-1)&mask);
    const int n=pos<(uint64_t)width?(int)pos:width;
    for(int lag=1;lag<n && n-lag>=a->length;lag++){
        int j=(t+width-lag)&mask;
        if(text[j]!=text[t]) continue;
        if(a->length>1&&text[(j+width+1-a->length)&mask]!=text[(t+width+1-a->length)&mask])continue;
        int l=1;
        while(l<n-lag && text[(j+width-l)&mask]==text[(t+width-l)&mask])l++;
        offer(a,l,text[(j+1)&mask],1.,pos<(uint64_t)width || l<n-lag);
    }
}

#pragma once
// NUL-framed records. Match the index convention used by the corpus audit.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <assert.h>
#include <stdlib.h>
static size_t body_start(const uint8_t *b,size_t at,size_t end) {
    while(at<end) {
        while(at<end && (b[at]==' ' || b[at]=='\t'||b[at]=='\r'||b[at]=='\n'))at++;
        if(end-at<9 || (memcmp(b+at,"// file: ",9)&&memcmp(b+at,"// repo: ",9)))return at;
        while(at<end && b[at]!='\n')at++;
    }
    return end;
}
typedef struct {size_t start,end,body;int id;} Document;
typedef struct {int id,slot;size_t offset;} Slice;
static int documents(const uint8_t *b,size_t n,Document **out,int complete_only) {
    int used=0,cap=512;
    Document *v=malloc(cap*sizeof *v);assert(v);
    for(size_t p=0;p<n;){
        const uint8_t *zero=memchr(b+p,0,n-p);
        if(!zero && complete_only)break;
        size_t end=zero?(size_t)(zero-b):n;
        if(end>p){
            if(used==cap){cap*=2;v=realloc(v,cap*sizeof *v);assert(v);}
            v[used]=(Document){p,end,body_start(b,p,end),used};used++;
        }
        p=end+1;
    }
    *out=v;return used;
}
static int interior(const Document *d,int count,int T,int skip,int per,Slice *out) {
    int n=0;
    for(int i=0;i<count;i++){
        size_t at=d[i].body+skip;
        if(d[i].end<=at)continue;
        int slots=(int)((d[i].end-at-1)/T);
        int keep=slots<per?slots:per;
        for(int k=0;k<keep;k++){
            int slot=keep==1?(slots-1)/2:k*(slots-1)/(keep-1);
            out[n++]=(Slice){i,slot,at+(size_t)slot*T};
        }
    }
    return n;
}

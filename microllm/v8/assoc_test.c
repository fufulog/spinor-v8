#include "associative.h"
#include "memory.h"
#include "copy_ref.h"
#include <stdio.h>
// Brute force reference. The test corpus has sparse exact repetitions, so the
// 64-candidate cap is not reached. Verify wrap, boundaries and conflicts.
static Match brute(const uint8_t *x,int n,const uint8_t *q,int z,int gap){
    int first=n>HISTORY?n-HISTORY:0;
    Match best={.y=-1};
    int candidates[256]={0},length[256]={0};
    for(int j=n-2;j>=first+3;j--){
        if(memcmp(x+j-3,q+z-4,4))continue;
        int l=4;
        while(l<48&&l<z&&j-l>=first&&x[j-l]==q[z-l-1])l++;
        int y=x[j+1];
        candidates[y]++;best.total++;
        if(l>length[y])length[y]=l;
        if(l>best.span){best.y=y;best.span=l;best.distance=n-1-j+gap;}
    }
    if(best.y>=0){
        best.votes=candidates[best.y];
        for(int y=0;y<256;y++)if(y!=best.y&&length[y]>best.rival)best.rival=length[y];
    }
    return best;
}
static void equal_match(Match a,Match b){
    assert(a.y==b.y&&a.distance==b.distance&&a.span==b.span&&
           a.rival==b.rival&&a.total==b.total&&a.votes==b.votes);
}
int main(void){
    enum { N=18000 };
    uint8_t x[N];Working w={0};Working ex;
    for(int t=0;t<N;t++){
        x[t]=(uint8_t)(pmix(t+1)%16);
        if(t>100&&t%51<16)x[t]=x[t-91];
        working_observe(&w,x[t]);
        if(t>=3)equal_match(working_query(&w,x+t,t+1,0),brute(x,t+1,x,t+1,0));
    }
    compile_lexical(&ex,x,4096);
    for(int t=4099;t<8192;t++)
        equal_match(working_query(&ex,x+t,t-4095,t-4095),brute(x,4096,x+4096,t-4095,t-4095));
    working_reset(&w);assert(working_query(&w,x+5,6,0).y==-1);
    memset(x,7,sizeof x);compile_lexical(&w,x,N);
    Match m=working_query(&w,x+N-1,N,0);
    assert(m.y==7&&m.distance==1&&m.total==64&&m.rival==0&&m.span==48);
    const uint8_t *arr[S4_NF];uint8_t *v=malloc(S4_NF*S4_LEN);
    FILE *fp=fopen("data/blood_val.bin","rb");
    assert(fp&&v&&fread(v,S4_LEN,S4_NF,fp)==S4_NF&&!fclose(fp));
    for(int i=0;i<S4_NF;i++)arr[i]=v+i*S4_LEN;
    CopyCache *cc=malloc(sizeof *cc);assert(cc);build_copy_cache(arr,cc);
    OldCopy *idx=malloc(sizeof *idx);assert(idx);
    for(int i=0;i<S4_NF;i++){
        memset(idx,-1,sizeof *idx);
        for(int t=0;t<S4_LEN;t++){
            Match a=previous_copy(idx,arr[i],t);
            assert(cc->cp_tok[i][t]==a.y);
            if(a.y>=0)assert(match_bucket(&a)==cc->cp_bkt[i][t]&&cc->cp_sc[i][t]==log1pf(a.span));
        }
    }
    printf("OK %d live + 4093 external brute force, 64-probe cap, %d legacy matches, %zu + %zu bytes\n",
           N-3,S4_NF*S4_LEN,sizeof(Lexical),sizeof(Working)-sizeof(Lexical));
    free(idx);free(cc);free(v);return 0;
}

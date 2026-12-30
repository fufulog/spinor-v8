// Brute-force, record-aware comparison and exact record reconstruction.
// Outputs only aggregate counts, never any source content.
#include "fm.h"
#include <omp.h>
static uint8_t *get_input(const char *path,size_t n){
    FILE *f=fopen(path,"rb");assert(f);uint8_t *x=malloc(n);
    assert(x&&fread(x,1,n,f)==n&&!fclose(f));return x;
}
static void check_all(int n){
    char path[256];snprintf(path,sizeof path,"runs/v9/model/%d.fm",n);
    Index9 p;assert(fm_load(&p,path)&&p.rows==(uint32_t)n);
    uint8_t *data=get_input(n==128000?"runs/v9/expanded.bin":"runs/v8/data/train.bin",(size_t)n*129);
    // Since equal contexts are ordered by row, start the LF walk at each
    // empty prefix. Verify every emitted label and each terminal boundary.
    #pragma omp parallel for schedule(static)
    for(int i=0;i<n;i++){
        uint32_t pos=i;
        for(int j=0;j<=128;j++){
            assert(pos<p.n);
            uint8_t b=p.b[pos];assert((j==128)==(!b));
            assert((b?b:p.tail[rank9(&p,pos,0)])==data[i*129+j]);
            if(b)pos=p.c[b]+rank9(&p,pos,b);
        }
    }
    uint8_t *v=get_input("runs/v8/data/val.bin",129*40);
    int rows=n==498?48:n==16000?6:2;
    long top=0,seen=0,terminal=0;
    #pragma omp parallel for schedule(dynamic,1) reduction(+:seen,terminal) reduction(max:top)
    for(int i=0;i<rows;i++){
        uint8_t *a=i%2?v+(i/2)*129:data+((i*6731)%n)*129;
        Match9 state={0};
        for(int t=0;t<128;t++){
            Offers f,ref={0};
            advance9(&p,&state,a+t,t+1);fm_offers(&p,state,&f);
            if(n==128000&&t>12&&t%16!=0&&t!=127)continue;
            for(int u=0;u<n;u++){
                const uint8_t *raw=data+u*129;
                int j=0;
                while(j<128){
                    const uint8_t *hit=memchr(raw+j,a[t],128-j);
                    if(!hit)break;
                    j=(int)(hit-raw);
                    int l=1;while(l<=j && l<=t && raw[j-l]==a[t-l])l++;
                    offer(&ref,l,raw[j+1],1,j<127);
                    j++;
                }
            }
            assert(ref.length==f.length && ref.count==f.count && ref.distinct==f.distinct);
            assert(!memcmp(ref.w,f.w,sizeof f.w)&&!memcmp(ref.extend,f.extend,sizeof f.extend));
            int best=0;for(int j=0;j<256;j++){
                if(ref.w[j]>ref.w[best])best=j;
                terminal+=(long)(ref.w[j]-ref.extend[j]);
            }
            assert(best==f.winner);
            top=f.count>top?f.count:top;
            seen++;
        }
    }
    assert(terminal>0);
    printf("archive rows=%d payload=%zu resident=%zu restored=%u queries=%ld max_tie=%ld terminals=%ld\n",
           n,p.bytes,p.ram,p.n,seen,top,terminal);
    fm_free(&p);free(data);free(v);
}
int main(void){
    setvbuf(stdout,NULL,_IOLBF,0);
    check_all(498);check_all(16000);check_all(128000);
}

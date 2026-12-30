// Compile a BWT of reversed prefixes of exactly the allowed optimizer spans.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include <unistd.h>
#include "fm_format.h"
using std::vector;
constexpr uint32_t W=129;
static_assert(sizeof(FM9Header)==32);
static void build(const uint8_t *x,uint32_t n,const char *path){
    const double start=omp_get_wtime();
    const uint32_t N=n*W;
    vector<uint8_t> rev(N);
    vector<uint32_t> order(N);
    std::array<uint32_t,65537> start_at{};
    auto bin=[&](uint32_t p){
        unsigned k=p%W;
        return k==0?0:256*(int)x[p-1]+(k<2?0:x[p-2]);
    };
    for(uint32_t i=0;i<n;i++){
        for(uint32_t j=0;j<W;j++){
            uint32_t p=i*W+j;
            assert(x[p]);rev[i*W+W-1-j]=x[p];
            start_at[bin(p)+1]++;
        }
    }
    for(int i=0;i<65536;i++)start_at[i+1]+=start_at[i];
    auto head=start_at;
    for(uint32_t i=0;i<N;i++)order[head[bin(i)]++]=i;
    // First two preceding bytes are already equal. Ties use record order.
    auto less=[&](uint32_t a,uint32_t b){
        uint32_t j=a%W,k=b%W,len=std::min(j,k);
        int c=0;
        if(len>2)c=std::memcmp(rev.data()+a-j+W-j+2,rev.data()+b-k+W-k+2,len-2);
        return c?c<0:j!=k?j<k:a<b;
    };
    #pragma omp parallel for schedule(dynamic,8)
    for(int j=0;j<65536;j++){
        if(start_at[j+1]>start_at[j]+1)
            std::sort(order.begin()+start_at[j],order.begin()+start_at[j+1],less);
    }
    vector<uint8_t> out(N+n);
    uint32_t k=0;
    for(uint32_t j=0;j<N;j++){
        uint32_t p=order[j];bool last=p%W==W-1;
        out[j]=last?0:x[p];
        if(last)out[N+k++]=x[p];
        if(j&&bin(p)==bin(order[j-1]))assert(less(order[j-1],p));
    }
    assert(k==n);
    FM9Header h={"SPFM9v1",n,W,fm9_fingerprint(out.data(),out.size()),0};
    char temp[512];assert(strlen(path)<460);snprintf(temp,sizeof temp,"%s.tmp.%d",path,getpid());
    FILE *f=fopen(temp,"wbx");
    assert(f&&fwrite(&h,sizeof h,1,f)==1&&fwrite(out.data(),1,out.size(),f)==out.size()&&!fclose(f));
    assert(!rename(temp,path));
    printf("archive %s rows=%u corpus=%u bytes=%zu sec=%.4f\n",path,n,N,out.size()+sizeof h,omp_get_wtime()-start);
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    long count=strtol(argv[1],nullptr,10);
    if(count!=498 && count!=16000 && count!=128000)return 2;
    FILE *f=fopen(count==128000?"runs/v9/expanded.bin":"runs/v8/data/train.bin","rb");assert(f);
    vector<uint8_t> x(count*W);assert(fread(x.data(),1,x.size(),f)==x.size()&&!fclose(f));
    build(x.data(),count,argv[2]);
}

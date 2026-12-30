#define _DEFAULT_SOURCE
#define main unused_base_main
/* Redirect the format diagnostic to stderr so stdout is clean CSV. */
#include <stdio.h>
#include <assert.h>
#undef _DEFAULT_SOURCE
#define printf(...) fprintf(stderr,__VA_ARGS__)
#include "bench_bc5_kv.c"
#undef main
#undef printf

static void test_norm(CuApi *C, CUfunction enc, CUfunction dump, int fmt, int channels){
    enum { N=4*32 };
    int D=32,T=4;
    uint32_t x[N];
    float out[2*N];
    for(int j=0;j<4;j++){
        double norm2=0;
        for(int i=0;i<D;i++){
            float a=j==1?-.125f:j==2?((i%4)==0?.25f:0.f):.125f;
            x[j*D+i]=pack_vp(a,a); norm2+=2*a*a;
        }
        assert(norm2==1);
    }
    CUdeviceptr p,b,o;
    CHECK_CU(C->cuMemAlloc(&p,sizeof x));
    CHECK_CU(C->cuMemAlloc(&b,128));
    CHECK_CU(C->cuMemAlloc(&o,sizeof out));
    CHECK_CU(C->cuMemcpyHtoD(p,x,sizeof x));
    void *args[]={&p,&b,&T,&D};
    CHECK_CU(C->cuLaunchKernel(enc,1,1,1,8,1,1,0,NULL,args,NULL));
    CUDA_ARRAY3D_DESCRIPTOR ad={32,4,0,fmt,(unsigned)channels,0};
    CUarray arr; CHECK_CU(C->cuArray3DCreate(&arr,&ad));
    CUDA_MEMCPY2D cp={0};
    cp.srcMemoryType=CU_MEMTYPE_DEVICE; cp.srcDevice=b; cp.srcPitch=128;
    cp.dstMemoryType=CU_MEMTYPE_ARRAY; cp.dstArray=arr;
    cp.WidthInBytes=128; cp.Height=1;
    CHECK_CU(C->cuMemcpy2D(&cp));
    CUDA_RESOURCE_DESC rd={0}; rd.res.array.hArray=arr;
    CUDA_TEXTURE_DESC td={0};
    td.addressMode[0]=td.addressMode[1]=td.addressMode[2]=CU_TR_ADDR_CLAMP;
    uint64_t block[16];
    CHECK_CU(C->cuMemcpyDtoH(block,b,sizeof block));
    fprintf(stderr,"counterexample BC4 first=%016llx endpoint=(%d,%d), code=%d; ideal=%.9f\n",
            (unsigned long long)block[0],(int)(int8_t)block[0],(int)(int8_t)(block[0]>>8),(int)((block[0]>>16)&7),1024./889.);
    for(int linear=0;linear<2;linear++){
        td.filterMode=linear;
        CUtexObject tex; CHECK_CU(C->cuTexObjectCreate(&tex,&rd,&td,NULL));
        void *a[]={&tex,&o,&T,&D};
        CHECK_CU(C->cuLaunchKernel(dump,1,1,1,32,4,1,0,NULL,a,NULL));
        CHECK_CU(C->cuMemcpyDtoH(out,o,sizeof out));
        double s=0,dot=0;
        for(int j=0;j<64;j++){s+=out[j]*out[j];dot+=.125*out[j];}
        fprintf(stderr,"filter=%d texel=(%.9f,%.9f) norm=%.9f dot=%.9f\n",linear,out[0],out[1],sqrt(s),dot);
        assert(dot>1.10);
        CHECK_CU(C->cuTexObjectDestroy(tex));
    }
    CHECK_CU(C->cuArrayDestroy(arr));
    CHECK_CU(C->cuMemFree(p)); CHECK_CU(C->cuMemFree(b)); CHECK_CU(C->cuMemFree(o));
}
#include "micro_main.h"

// Appended by make_micro.py to the production microbenchmark. All arms
// evaluate the same dense attention. Each partition returns a softmax triple.
__device__ __forceinline__ void save_part(float m, float d, float2 v, float *parts,
                                         int h, int sid, int S, int warp, int c) {
    __shared__ float pk[8],den[8];
    __shared__ float2 a[8][32];
    if(c==0){pk[warp]=m; den[warp]=d;}
    a[warp][c]=v;
    __syncthreads();
    if(warp==0) {
        float mx=pk[0];
        #pragma unroll
        for(int i=1;i<8;i++) mx=fmaxf(mx,pk[i]);
        float sm=0,x=0,y=0;
        #pragma unroll
        for(int i=0;i<8;i++){
            float w=expf(pk[i]-mx);
            sm+=w*den[i]; x+=w*a[i][c].x; y+=w*a[i][c].y;
        }
        float *dst=parts+(h*S+sid)*68;
        if(!c){dst[0]=mx;dst[1]=sm;}
        ((float2*)(dst+4))[c]=make_float2(x,y);
    }
}
extern "C" __global__ void finish_parts(const float *parts, float2 *out, int S) {
    int h=blockIdx.x, warp=threadIdx.x>>5, c=threadIdx.x&31;
    float m=-1e30f,den=0;
    float2 a=make_float2(0,0);
    for(int i=warp;i<S;i+=8){
        const float *p=parts+(h*S+i)*68;
        float2 z=((const float2*)(p+4))[c];
        float nm=fmaxf(m,p[0]);
        float eo=expf(m-nm), en=expf(p[0]-nm);
        den=den*eo+en*p[1]; a.x=a.x*eo+en*z.x; a.y=a.y*eo+en*z.y; m=nm;
    }
    reduce_8warps_and_store(m,den,a,out,h,warp,c);
}
extern "C" __global__ void vector_fp16(const float2 *Q,const uint4 *K,const uint4 *V,
                                        const float *B,float *parts,int T,int D){
    int h=blockIdx.x, sid=blockIdx.y, S=gridDim.y;
    int tid=threadIdx.x, group=tid>>3, lane=tid&7;
    float2 q[4],a[4];
    #pragma unroll
    for(int i=0;i<4;i++){q[i]=Q[h*32+lane*4+i];a[i]=make_float2(0,0);}
    float beta=B[h],m=-1e30f,d=0;
    int n=T/S;
    #pragma unroll 2
    for(int t=sid*n+group;t<(sid+1)*n;t+=32){
        int off=t*(D/4)+h*8+lane;
        uint4 k=K[off],v=V[off];
        u32 k32[4]={k.x,k.y,k.z,k.w},v32[4]={v.x,v.y,v.z,v.w};
        float s=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            float2 p=unpack_vp(k32[i]);
            s+=q[i].x*p.x+q[i].y*p.y;
        }
        #pragma unroll
        for(int o=4;o;o>>=1) s+=__shfl_xor_sync(0xffffffffu,s,o,8);
        s*=beta;
        float nm=fmaxf(m,s),eo=expf(m-nm),en=expf(s-nm);
        d=d*eo+en; m=nm;
        #pragma unroll
        for(int i=0;i<4;i++){
            float2 z=unpack_vp(v32[i]);
            a[i].x=a[i].x*eo+en*z.x;
            a[i].y=a[i].y*eo+en*z.y;
        }
    }
    // Use 8 groups of four rows for reduction, then the same save_part.
    __shared__ float pk[32],sm[32]; __shared__ float2 tmp[32][32];
    #pragma unroll
    for(int i=0;i<4;i++) tmp[group][lane*4+i]=a[i];
    if(!lane){pk[group]=m;sm[group]=d;}
    __syncthreads();
    int w=tid>>5,c=tid&31;
    float mx=pk[4*w];
    #pragma unroll
    for(int i=1;i<4;i++) mx=fmaxf(mx,pk[4*w+i]);
    float x=0,y=0,sum=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        float z=expf(pk[4*w+i]-mx);
        sum+=z*sm[4*w+i]; x+=z*tmp[4*w+i][c].x; y+=z*tmp[4*w+i][c].y;
    }
    save_part(mx,sum,make_float2(x,y),parts,h,sid,S,w,c);
}

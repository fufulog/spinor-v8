
// Appended to ridge_kernels.cu. This version uses trained per-head gains and
// *observed next-byte embeddings*. No surprise residual or current target.
typedef unsigned int V6Half;
__device__ __forceinline__ float2 mload(V6Half x) {
    float2 a; unpack_u32_f16(x,&a.x,&a.y);return a;
}
__device__ __forceinline__ V6Half mstore(float2 z) {return pack_u32_f16(z.x,z.y);}
__device__ __forceinline__ float2 mplus(float2 a,float2 b){return make_float2(a.x+b.x,a.y+b.y);}
__device__ __forceinline__ float2 mscale(float2 z,float a){return make_float2(z.x*a,z.y*a);}
__device__ __forceinline__ float2 mmac(float2 a,float2 b,float2 s){
    return make_float2(fmaf(a.x,b.x,fmaf(-a.y,b.y,s.x)),fmaf(a.x,b.y,fmaf(a.y,b.x,s.y)));
}
__device__ __forceinline__ float2 mouter(float2 a,float2 b,float2 s){
    b.y=-b.y; return mmac(a,b,s);
}
__device__ __forceinline__ float2 mreduce(float2 z){return make_float2(reduce8(z.x),reduce8(z.y));}
__device__ __forceinline__ float lambda_h(float a) {return 0.5f+(a>20.0f?a:logf(1.0f+expf(a)));}

// One block per sequence/head. Each of 256 threads owns four adjacent
// coordinates in a row of each matrix. The only division per observed row
// is by 1 + phi^H P phi, which is >= 1 in exact arithmetic.
struct RlsScratch {
    float2 p[32],u[32],v[32]; float inv;
};
__device__ __forceinline__ float2 mdot4(const float2* row,const float2 *x) {
    int k=(threadIdx.x&7)*4;
    float2 z=make_float2(0,0);
    #pragma unroll
    for(int i=0;i<4;i++)z=mmac(row[i],x[k+i],z);
    return mreduce(z);
}
__device__ __forceinline__ void rls_write(float2 *P,float2 *A,RlsScratch& s,float2 target) {
    int lane=threadIdx.x,r=lane/8,k=4*(lane&7);
    float2 u=mdot4(P,s.p),v=mdot4(A,s.p);
    if(k==0){s.u[r]=u;s.v[r]=v;}
    __syncthreads();
    if(lane<32) {
        float2 z=s.p[lane],w=s.u[lane];
        float d=warp_sum32(z.x*w.x+z.y*w.y);
        if(lane==0)s.inv=__fdiv_rn(1.0f,1.0f+d);
    }
    __syncthreads();
    float2 a=mscale(s.u[r],-s.inv);
    float2 b=mscale(make_float2(target.x-s.v[r].x,target.y-s.v[r].y),s.inv);
    #pragma unroll
    for(int i=0;i<4;i++) {
        float2 f=s.u[k+i];
        P[i]=mouter(a,f,P[i]);
        A[i]=mouter(b,f,A[i]);
    }
    __syncthreads();
}

// Training-policy replay and numerical control. Stores are rounded *at
// chunk boundaries*, including before the first query. 'C=1' writes each
// observed transition before the next read, 'C=16' matches training.
extern "C" __global__ void v6_rls_replay(
    const float *xr,const float *xi,const float *pr,const float *pi,const int *ids,
    const float *er,const float *ei,const float *rl,const float *gain,
    const float *a0r,const float *a0i,
    float *yr,float *yi,int T,int H,int C,int round_state) {
    int h=blockIdx.y,b=blockIdx.x,l=threadIdx.x,r=l/8,j=(l&7)*4,D=H*32;
    __shared__ RlsScratch s;
    float2 P[4],A[4];
    float il=__fdiv_rn(1.0f,lambda_h(rl[h]));
    #pragma unroll
    for(int i=0;i<4;i++){
        int idx=h*1024+r*32+j+i;
        P[i]=make_float2(r==j+i?il:0,0);
        A[i]=a0r?make_float2(a0r[idx],a0i[idx]):make_float2(0,0);
    }
    for(int t0=0;t0<T;t0+=C) {
        if(round_state) {
            #pragma unroll
            for(int i=0;i<4;i++){P[i]=mload(mstore(P[i]));A[i]=mload(mstore(A[i]));}
        }
        for(int t=t0;t<min(t0+C,T);t++) {
            int base=(b*T+t)*D+h*32;
            if(l<32)s.p[l]=make_float2(pr[base+l],pi[base+l]);
            __syncthreads();
            float2 z=mdot4(A,s.p);
            if(j==0){yr[base+r]=xr[base+r]+gain[h]*z.x;yi[base+r]=xi[base+r]+gain[h]*z.y;}
            __syncthreads();
        }
        if(t0+C>=T)break;
        for(int t=t0;t<t0+C;t++){
            int base=(b*T+t)*D+h*32, emb=ids[b*T+t+1]*D+h*32+r;
            if(l<32)s.p[l]=make_float2(pr[base+l],pi[base+l]);
            __syncthreads();
            rls_write(P,A,s,make_float2(er[emb],ei[emb]));
        }
    }
}

// Store additive FP16 (G,B) snapshots for independent PCG reads at each
// chunk. Each snapshot is taken BEFORE that chunk's transitions are known.
extern "C" __global__ void v6_snapshot(
    const float *pr,const float *pi,const int *ids,const float *er,const float *ei,
    const float *rl,const float *a0r,const float *a0i,
    V6Half *G,V6Half *B,int T,int H) {
    int b=blockIdx.x,h=blockIdx.y,l=threadIdx.x,r=l/8,k=(l&7)*4,D=32*H;
    int nc=(T+15)/16;
    float lam=lambda_h(rl[h]);
    float2 g[4],a[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        int idx=h*1024+r*32+k+i;
        g[i]=make_float2(0,0);
        a[i]=a0r?make_float2(lam*a0r[idx],lam*a0i[idx]):make_float2(0,0);
    }
    for(int c=0;c<nc;c++) {
        int off=((b*nc+c)*H+h)*1024+4*l;
        #pragma unroll
        for(int i=0;i<4;i++) {
            V6Half x=mstore(g[i]),y=mstore(a[i]);
            G[off+i]=x;B[off+i]=y; g[i]=mload(x);a[i]=mload(y);
        }
        if(c+1==nc)break;
        for(int t=c*16;t<(c+1)*16;t++) {
            int p=(b*T+t)*D+h*32, e=ids[b*T+t+1]*D+h*32+r;
            float2 u=make_float2(pr[p+r],pi[p+r]),v=make_float2(er[e],ei[e]);
            #pragma unroll
            for(int i=0;i<4;i++) {
                float2 z=make_float2(pr[p+k+i],pi[p+k+i]);
                g[i]=mouter(u,z,g[i]);a[i]=mouter(v,z,a[i]);
            }
        }
    }
}
extern "C" __global__ void v6_read_pcg(
    const float *xr,const float *xi,const float *pr,const float *pi,const float *rl,
    const float *gain,const V6Half *G,const V6Half *B,float *yr,float *yi,int T,int H,int K) {
    int t=blockIdx.x,h=blockIdx.y,d=threadIdx.x;
    int off=(t*H+h)*32+d, c=(t/T)*((T+15)/16)+(t%T)/16;
    __shared__ float sr[32],si[32],zr[32],zi[32];
    if(d<32){sr[d]=pr[off];si[d]=pi[off];}
    __syncthreads();
    float rn=0;
    ridge_pcg_head_256(G,B,c*H+h,lambda_h(rl[h]),K,0,sr,si,zr,zi,&rn);
    __syncthreads();
    if(d<32){yr[off]=xr[off]+gain[h]*zr[d];yi[off]=xi[off]+gain[h]*zi[d];}
}

// One log loss and greedy hit per position. The target is passed only here.
extern "C" __global__ void v6_metrics(const float *logits,const int *labels,float2 *out) {
    int t=blockIdx.x, i=threadIdx.x, y=labels[t];
    float x=logits[t*256+i];
    __shared__ float s[256];
    s[i]=x;
    __syncthreads();
    for(int d=128;d;d>>=1) {if(i<d)s[i]=fmaxf(s[i],s[i+d]);__syncthreads();}
    float m=s[0];
    __syncthreads();
    s[i]=expf(x-m);
    __syncthreads();
    for(int d=128;d;d>>=1) {if(i<d)s[i]+=s[i+d];__syncthreads();}
    if(i==0)out[t]=make_float2((logf(s[0])+m-logits[t*256+y])*1.44269504089f,m==logits[t*256+y]);
}

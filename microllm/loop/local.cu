// Forward-only M3 local head. Tables are read only during a chunk. Query t
// uses the previous ring for t-age < 0 and this chunk's tape otherwise.
#define W 256
__device__ __forceinline__ float sp(float x) {
    return x>20.f?x:logf(1.f+expf(x));
}
__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for(int k=16;k;k>>=1) x+=__shfl_xor_sync(0xffffffff,x,k);
    return x;
}
__device__ __forceinline__ void rotate(float *r,float *i,int j,float c,float s) {
    float a=r[j],b=i[j];
    r[j]=c*a+s*b;i[j]=c*b-s*a;
}
// The normalized Q/K scratch is dead once this head finishes. The other
// three mixers have already read it. Avoid a separate allocation.
extern "C" __global__ void spin_rotate(float *qr,float *qi,float *kr,float *ki,
                          const float *omega,int T,int H,int pos) {
    int j=blockIdx.x*blockDim.x+threadIdx.x,D=H*32;
    if(j>=T*D) return;
    float th=omega[j%D]*(float)(pos+j/D),c=cosf(th),s=sinf(th);
    rotate(qr,qi,j,c,s);rotate(kr,ki,j,c,s);
}
extern "C" __global__ void spin_local(
        float *qr,float *qi,float *kr,float *ki,const float *vr,const float *vi,
        const float *omega,const float *beta0,const float *gamma0,const float *gain,
        float *old_kr,float *old_ki,float *old_vr,float *old_vi,float *yr,float *yi,
        int T,int H,int pos) {
    __shared__ float score[W];
    int t=blockIdx.x,h=blockIdx.y,d=threadIdx.x&31;
    int warp=threadIdx.x>>5,warps=blockDim.x>>5,D=H*32;
    int g=pos+t,j=t*D+h*32+d,b=h*W*32+d,n=min(W,g+1);
    float beta=sp(beta0[h]),gamma=.05f*sp(gamma0[h]),gn=gain[h];
    float a=qr[j],c=qi[j];
    if(T==1) {
        // Compute position zero in registers without a kernel boundary.
        float th=omega[h*32+d]*(float)g,cs=cosf(th),sn=sinf(th);
        float ra=cs*a+sn*c,rc=cs*c-sn*a;
        a=ra;c=rc;
        if(warp==0) {
            int q=b+(g&(W-1))*32;
            float x=kr[j],y=ki[j];
            old_kr[q]=cs*x+sn*y;old_ki[q]=cs*y-sn*x;
            old_vr[q]=vr[j];old_vi[q]=vi[j];
        }
        __syncthreads();
    }
    for(int age=warp;age<n;age+=warps) {
        int r=b+((g-age)&(W-1))*32,k=j-age*D;
        bool recent=T>1 && age<=t;
        float u=recent?kr[k]:old_kr[r],v=recent?ki[k]:old_ki[r];
        float dot=sum32(a*u+c*v);
        if(!d) score[age]=beta*dot-gamma*(float)age;
    }
    __syncthreads();
    if(warp) return;
    float peak=-1e30f,z=0,ar=0,ai=0;
    // Keep the original online softmax update order for bitwise replay.
    #pragma unroll 8
    for(int age=0;age<n;age++) {
        int r=b+((g-age)&(W-1))*32,k=j-age*D;
        bool recent=T>1 && age<=t;
        float u=recent?vr[k]:old_vr[r],v=recent?vi[k]:old_vi[r];
        float sc=score[age],next=fmaxf(peak,sc);
        float prev=__expf(peak-next),cur=__expf(sc-next);
        z=z*prev+cur;
        ar=fmaf(cur,u,ar*prev);ai=fmaf(cur,v,ai*prev);peak=next;
    }
    float inv=1.f/z;
    yr[j]+=gn*ar*inv;yi[j]+=gn*ai*inv;
}
extern "C" __global__ void spin_commit(
        const float *kr,const float *ki,const float *vr,const float *vi,
        float *old_kr,float *old_ki,float *old_vr,float *old_vi,int T,int H,int pos) {
    int D=H*32,j=blockIdx.x*blockDim.x+threadIdx.x+max(0,T-W)*D;
    if(j>=D*T) return;
    int d=j%D,h=d/32,age=(pos+j/D)&(W-1),b=(h*W+age)*32+(d&31);
    old_kr[b]=kr[j];old_ki[b]=ki[j];old_vr[b]=vr[j];old_vi[b]=vi[j];
}

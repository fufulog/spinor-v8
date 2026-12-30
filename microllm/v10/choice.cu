// Local implementation. The cutlass prefix is an experimental name only.
// One independent warp per output row. Start with lane-local maxima, then
// prefer the lowest byte on ties just like the serial 256-way argmax.
extern "C" __global__ void cutlass_choice10(const float *scores,int *result,int n){
    int row=blockIdx.x*8+(threadIdx.x>>5),lane=threadIdx.x&31;
    if(row>=n)return;
    const float *p=scores+row*256;
    float best=p[lane];int at=lane;
    bool bad=!isfinite(best);
    #pragma unroll
    for(int k=lane+32;k<256;k+=32){
        float v=p[k];
        bad|=!isfinite(v);
        if(v>best){best=v;at=k;}
    }
    unsigned invalid=__ballot_sync(0xffffffff,bad);
    #pragma unroll
    for(int stride=16;stride>0;stride>>=1){
        float other=__shfl_xor_sync(0xffffffff,best,stride);
        int idx=__shfl_xor_sync(0xffffffff,at,stride);
        if(other>best||(other==best&&idx<at)){best=other;at=idx;}
    }
    if(lane==0)result[row]=invalid?-1:at;
}

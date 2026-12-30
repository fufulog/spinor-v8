// Real SM 120 GPU Hardware BC5_SNORM Texture-Unit KV Compression Kernels
// Compiled via NVRTC into runs/v8/build/v8_bc5_kv.ptx
// Tests:
//   1. Parallel 4x4 BC5_SNORM block encoder (1 thread per 4x4 complex tile = 16 bytes)
//   2. Hardware TMU decode sanity check (tex2D<float4> on CU_AD_FORMAT_BC5_SNORM)
//   3. Exact Attention Decode Shootout (1 query over T tokens x H=8 heads x HD=32 complex):
//        - attn_fp16:    FP16 global memory baseline (256 B/tok/H)
//        - attn_bc5_sw:  BC5_SNORM software decode from global memory (64 B/tok/H, 4.00x CR)
//        - attn_bc5_tmu: BC5_SNORM hardware TMU tex2D<float4> from CUarray (64 B/tok/H, 4.00x CR)

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

__device__ __forceinline__ float h2f(u16 h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ u16 f2h(float f) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ float2 unpack_vp(u32 p) {
    return make_float2(h2f((u16)(p & 0xFFFFu)), h2f((u16)(p >> 16)));
}

__device__ __forceinline__ i8 f_to_snorm8_dev(float x) {
    x = fminf(1.0f, fmaxf(-1.0f, x));
    int q = __float2int_rn(x * 127.0f);
    q = max(-127, min(127, q));
    return (i8)q;
}

__device__ __forceinline__ float snorm8_to_f_dev(i8 v) {
    return (v <= -127) ? -1.0f : ((float)v * (1.0f / 127.0f));
}

__device__ __forceinline__ u64 encode_bc4s_block(const float vals[16]) {
    float mn = vals[0], mx = vals[0];
    #pragma unroll
    for (int i = 1; i < 16; i++) {
        mn = fminf(mn, vals[i]);
        mx = fmaxf(mx, vals[i]);
    }
    i8 e0 = f_to_snorm8_dev(mx);
    i8 e1 = f_to_snorm8_dev(mn);
    if (e0 == e1) {
        if (e0 < 127) e0 = (i8)(e0 + 1);
        else e1 = (i8)(e1 - 1);
    }
    float a0 = snorm8_to_f_dev(e0);
    float a1 = snorm8_to_f_dev(e1);
    float span = a0 - a1;
    float inv_span = (span > 1e-7f) ? (7.0f / span) : 0.0f;

    u64 idx_bits = 0ULL;
    #pragma unroll
    for (int i = 0; i < 16; i++) {
        float v = fminf(a0, fmaxf(a1, vals[i]));
        // Exact uniform 8-level ramp: k=0 -> a0, k=7 -> a1; BC4 index mapping:
        // pal[0]=a0 (step 0), pal[1]=a1 (step 7), pal[2..7]=steps 1..6
        int step = __float2int_rn((a0 - v) * inv_span);
        step = max(0, min(7, step));
        u32 code = (step == 0) ? 0u : ((step == 7) ? 1u : (u32)(step + 1));
        idx_bits |= ((u64)code << (3 * i));
    }
    u64 lo = (u64)(u8)e0 | ((u64)(u8)e1 << 8) | (idx_bits << 16);
    return lo;
}

__device__ __forceinline__ float decode_bc4s_elem(u64 blk, int elem) {
    i8 e0 = (i8)(blk & 0xFFu);
    i8 e1 = (i8)((blk >> 8) & 0xFFu);
    u32 code = (u32)((blk >> (16 + 3 * elem)) & 7u);
    float a0 = snorm8_to_f_dev(e0);
    float a1 = snorm8_to_f_dev(e1);
    if (code == 0u) return a0;
    if (code == 1u) return a1;
    if (e0 > e1) {
        return ((float)(8u - code) * a0 + (float)(code - 1u) * a1) * (1.0f / 7.0f);
    } else {
        if (code == 6u) return -1.0f;
        if (code == 7u) return 1.0f;
        return ((float)(6u - code) * a0 + (float)(code - 1u) * a1) * (1.0f / 5.0f);
    }
}

// 1. Parallel GPU BC5_SNORM 4x4 encoder:
//    in_fp16[T][D] (u32 packed FP16 complex pairs, D = 256 = 8 heads x 32 complex dims)
//    out_bc5[T/4][D/4] (uint4 = 16 bytes per 4x4 block: x,y = Re BC4S; z,w = Im BC4S)
extern "C" __global__ void bc5_encode_4x4(const u32 *in_fp16, uint4 *out_bc5, int T, int D) {
    int bx = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. D/4 - 1
    int by = blockIdx.y * blockDim.y + threadIdx.y; // 0 .. T/4 - 1
    int nbx = D >> 2, nby = T >> 2;
    if (bx >= nbx || by >= nby) return;

    float rr[16], ii[16];
    int x0 = bx << 2, y0 = by << 2;
    #pragma unroll
    for (int dy = 0; dy < 4; dy++) {
        const u32 *row = in_fp16 + (size_t)(y0 + dy) * (size_t)D + x0;
        #pragma unroll
        for (int dx = 0; dx < 4; dx++) {
            float2 c = unpack_vp(row[dx]);
            rr[dy * 4 + dx] = c.x;
            ii[dy * 4 + dx] = c.y;
        }
    }
    u64 br = encode_bc4s_block(rr);
    u64 bi = encode_bc4s_block(ii);
    uint4 blk;
    blk.x = (u32)(br & 0xFFFFFFFFu);
    blk.y = (u32)(br >> 32);
    blk.z = (u32)(bi & 0xFFFFFFFFu);
    blk.w = (u32)(bi >> 32);
    out_bc5[(size_t)by * (size_t)nbx + (size_t)bx] = blk;
}

// 2. Hardware TMU decode parity check kernel
extern "C" __global__ void bc5_tmu_dump(cudaTextureObject_t tex, float2 *out, int T, int D) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= D || y >= T) return;
    float4 v = tex2D<float4>(tex, (float)x + 0.5f, (float)y + 0.5f);
    out[(size_t)y * (size_t)D + (size_t)x] = make_float2(v.x, v.y);
}

__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// Shared helper to merge 8 warps' online-softmax results per head
__device__ void reduce_8warps_and_store(
    float my_max, float my_den, float2 my_agg,
    float2 *out, int h, int warp, int c
) {
    __shared__ float smax[8], sden[8];
    __shared__ float2 sagg[8][32];
    if (c == 0) { smax[warp] = my_max; sden[warp] = my_den; }
    sagg[warp][c] = my_agg;
    __syncthreads();
    if (warp == 0) {
        float gmax = smax[0];
        #pragma unroll
        for (int w = 1; w < 8; w++) gmax = fmaxf(gmax, smax[w]);
        float gden = 0.0f;
        float2 gagg = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int w = 0; w < 8; w++) {
            float sc = expf(smax[w] - gmax);
            gden += sden[w] * sc;
            gagg.x += sagg[w][c].x * sc;
            gagg.y += sagg[w][c].y * sc;
        }
        float inv = 1.0f / (gden + 1e-20f);
        out[h * 32 + c] = make_float2(gagg.x * inv, gagg.y * inv);
    }
}

// 3A. FP16 global-memory exact attention (grid=(H,1), block=256 = 8 warps x 32 lanes)
extern "C" __global__ void attn_fp16(
    const float2 *q_all, const u32 *k_fp16, const u32 *v_fp16,
    const float *beta_all, float2 *out, int T, int D
) {
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    int col = h * 32 + c;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    for (int t = warp; t < T; t += 8) {
        size_t off = (size_t)t * (size_t)D + (size_t)col;
        float2 k = unpack_vp(k_fp16[off]);
        float2 v = unpack_vp(v_fp16[off]);
        float s = beta * warp_sum32(q.x * k.x + q.y * k.y);
        float nm = fmaxf(m, s);
        float eold = expf(m - nm);
        float enew = expf(s - nm);
        den = den * eold + enew;
        agg.x = agg.x * eold + enew * v.x;
        agg.y = agg.y * eold + enew * v.y;
        m = nm;
    }
    reduce_8warps_and_store(m, den, agg, out, h, warp, c);
}

// 3B. BC5_SNORM Software Decode from Global Memory (4 tokens processed per loaded 4x4 block!)
extern "C" __global__ void attn_bc5_sw(
    const float2 *q_all, const uint4 *k_bc5, const uint4 *v_bc5,
    const float *beta_all, float2 *out, int T, int D
) {
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    int nbx = D >> 2;
    int bx = (h * 32 + c) >> 2;
    int dx = c & 3;
    int nby = T >> 2;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    for (int by = warp; by < nby; by += 8) {
        size_t boff = (size_t)by * (size_t)nbx + (size_t)bx;
        uint4 kb = k_bc5[boff];
        uint4 vb = v_bc5[boff];
        u64 kbr = (u64)kb.x | ((u64)kb.y << 32);
        u64 kbi = (u64)kb.z | ((u64)kb.w << 32);
        u64 vbr = (u64)vb.x | ((u64)vb.y << 32);
        u64 vbi = (u64)vb.z | ((u64)vb.w << 32);
        #pragma unroll
        for (int dy = 0; dy < 4; dy++) {
            int el = dy * 4 + dx;
            float2 k = make_float2(decode_bc4s_elem(kbr, el), decode_bc4s_elem(kbi, el));
            float2 v = make_float2(decode_bc4s_elem(vbr, el), decode_bc4s_elem(vbi, el));
            float s = beta * warp_sum32(q.x * k.x + q.y * k.y);
            float nm = fmaxf(m, s);
            float eold = expf(m - nm);
            float enew = expf(s - nm);
            den = den * eold + enew;
            agg.x = agg.x * eold + enew * v.x;
            agg.y = agg.y * eold + enew * v.y;
            m = nm;
        }
    }
    reduce_8warps_and_store(m, den, agg, out, h, warp, c);
}

// 3C. BC5_SNORM Hardware TMU tex2D<float4> from CU_AD_FORMAT_BC5_SNORM CUarray!
extern "C" __global__ void attn_bc5_tmu(
    const float2 *q_all, cudaTextureObject_t texK, cudaTextureObject_t texV,
    const float *beta_all, float2 *out, int T, int D
) {
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    float fx = (float)(h * 32 + c) + 0.5f;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    // Process 4-token blocks per warp so 4x4 TMU block stays hot in L1 texture cache!
    for (int t0 = warp * 4; t0 < T; t0 += 32) {
        #pragma unroll
        for (int dy = 0; dy < 4; dy++) {
            float fy = (float)(t0 + dy) + 0.5f;
            float4 kv = tex2D<float4>(texK, fx, fy);
            float4 vv = tex2D<float4>(texV, fx, fy);
            float s = beta * warp_sum32(q.x * kv.x + q.y * kv.y);
            float nm = fmaxf(m, s);
            float eold = expf(m - nm);
            float enew = expf(s - nm);
            den = den * eold + enew;
            agg.x = agg.x * eold + enew * vv.x;
            agg.y = agg.y * eold + enew * vv.y;
            m = nm;
        }
    }
    reduce_8warps_and_store(m, den, agg, out, h, warp, c);
}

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

extern "C" __global__ void fp_unroll(
    const float2 *q_all, const u32 *k_fp16, const u32 *v_fp16,
    const float *beta_all, float2 *out, int T, int D
) {
    int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    int col = h * 32 + c;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    for (int t0 = warp*4; t0 < T; t0 += 32) {
#pragma unroll
for (int dy=0; dy<4; ++dy){ int t=t0+dy;
        size_t off = (size_t)t * (size_t)D + (size_t)col;
        float2 k = unpack_vp(k_fp16[off]);
        float2 v = unpack_vp(v_fp16[off]);
        float s = beta * warp_sum32(q.x * k.x + q.y * k.y);
        float nm = fmaxf(m, s);
        float eold = expf(m - nm);
        float enew = expf(s - nm);
        den = den * eold + enew;
        agg.x = agg.x * eold + enew * v.x;
        agg.y = agg.y * eold + enew * v.y;
        m = nm;
    }
    }
    reduce_8warps_and_store(m, den, agg, out, h, warp, c);
}

extern "C" __global__ void split_fp16(
    const float2 *q_all, const u32 *k_fp16, const u32 *v_fp16,
    const float *beta_all, float *out, int T, int D
) {
    int sid=blockIdx.y, S=gridDim.y; int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    int col = h * 32 + c;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    for (int t0 = warp*4 + sid*(T/S); t0 < (sid+1)*(T/S); t0 += 32) {
#pragma unroll
for (int dy=0; dy<4; ++dy){ int t=t0+dy;
        size_t off = (size_t)t * (size_t)D + (size_t)col;
        float2 k = unpack_vp(k_fp16[off]);
        float2 v = unpack_vp(v_fp16[off]);
        float s = beta * warp_sum32(q.x * k.x + q.y * k.y);
        float nm = fmaxf(m, s);
        float eold = expf(m - nm);
        float enew = expf(s - nm);
        den = den * eold + enew;
        agg.x = agg.x * eold + enew * v.x;
        agg.y = agg.y * eold + enew * v.y;
        m = nm;
    }
    }
    save_part(m, den, agg, out, h, sid, S, warp, c);
}

extern "C" __global__ void split_tmu(
    const float2 *q_all, cudaTextureObject_t texK, cudaTextureObject_t texV,
    const float *beta_all, float *out, int T, int D
) {
    int sid=blockIdx.y, S=gridDim.y; int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    float fx = (float)(h * 32 + c) + 0.5f;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    // Process 4-token blocks per warp so 4x4 TMU block stays hot in L1 texture cache!
    for (int t0 = warp*4 + sid*(T/S); t0 < (sid+1)*(T/S); t0 += 32) {
        #pragma unroll
        for (int dy = 0; dy < 4; dy++) {
            float fy = (float)(t0 + dy) + 0.5f;
            float4 kv = tex2D<float4>(texK, fx, fy);
            float4 vv = tex2D<float4>(texV, fx, fy);
            float s = beta * warp_sum32(q.x * kv.x + q.y * kv.y);
            float nm = fmaxf(m, s);
            float eold = expf(m - nm);
            float enew = expf(s - nm);
            den = den * eold + enew;
            agg.x = agg.x * eold + enew * vv.x;
            agg.y = agg.y * eold + enew * vv.y;
            m = nm;
        }
    }
    save_part(m, den, agg, out, h, sid, S, warp, c);
}
extern "C" __global__ void split_sw(
    const float2 *q_all, const uint4 *k_bc5, const uint4 *v_bc5,
    const float *beta_all, float *out, int T, int D
) {
    int sid=blockIdx.y, S=gridDim.y; int h = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, c = tid & 31;
    float2 q = q_all[h * 32 + c];
    float beta = beta_all[h];
    int nbx = D >> 2;
    int bx = (h * 32 + c) >> 2;
    int dx = c & 3;
    int nby = T >> 2;

    float m = -1e30f, den = 0.0f;
    float2 agg = make_float2(0.0f, 0.0f);
    for (int by = warp + sid*(nby/S); by < (sid+1)*(nby/S); by += 8) {
        size_t boff = (size_t)by * (size_t)nbx + (size_t)bx;
        uint4 kb = k_bc5[boff];
        uint4 vb = v_bc5[boff];
        u64 kbr = (u64)kb.x | ((u64)kb.y << 32);
        u64 kbi = (u64)kb.z | ((u64)kb.w << 32);
        u64 vbr = (u64)vb.x | ((u64)vb.y << 32);
        u64 vbi = (u64)vb.z | ((u64)vb.w << 32);
        #pragma unroll
        for (int dy = 0; dy < 4; dy++) {
            int el = dy * 4 + dx;
            float2 k = make_float2(decode_bc4s_elem(kbr, el), decode_bc4s_elem(kbi, el));
            float2 v = make_float2(decode_bc4s_elem(vbr, el), decode_bc4s_elem(vbi, el));
            float s = beta * warp_sum32(q.x * k.x + q.y * k.y);
            float nm = fmaxf(m, s);
            float eold = expf(m - nm);
            float enew = expf(s - nm);
            den = den * eold + enew;
            agg.x = agg.x * eold + enew * v.x;
            agg.y = agg.y * eold + enew * v.y;
            m = nm;
        }
    }
    save_part(m, den, agg, out, h, sid, S, warp, c);
}

// 3C. BC5_SNORM Hardware TMU tex2D<float4> from CU_AD_FORMAT_BC5_SNORM CUarray!

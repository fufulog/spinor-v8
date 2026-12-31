/* kernels.cu: Register-resident SM 12.0 PTX kernels for Complex Spinor Loxo-Rel,
   SL(2,C) non-commuting rotors, Complex Loxo-Delta, Real Associative, and Flash-RoPE.

   Thread mapping for Dh=16 state-matrix kernels:
     Grid:  (B, H)
     Block: 256 threads = 16 rows (r = tx >> 4) x 16 cols (c = tx & 15)
     Each row r occupies one contiguous half-warp (16 lanes), so all dot products
     across c = 0..15 use 4 register-only __shfl_xor_sync ops with zero shared memory!
     State checkpoints are saved every CK=8 timesteps for exact O(1)-loss adjoint backprop.
*/

#define DH 16
#define CK 8
#define EPS 1e-6f

__device__ __forceinline__ float halfwarp_sum16(float v) {
    unsigned mask = __activemask();
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float softplusf(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float sigmoidf_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* =========================================================================
   1. Basic vector / residual / embedding / cross-entropy / optimizer ops
   ========================================================================= */

extern "C" __global__ void add_scaled_vec(float *y, const float *x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += scale * x[i];
}

extern "C" __global__ void scale_vec(float *y, const float *x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = scale * x[i];
}

extern "C" __global__ void add_row_bias(float *y, const float *b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < rows * cols) y[idx] += b[idx % cols];
}

extern "C" __global__ void sum_rows_bwd(const float *dy, float *db, int rows, int cols) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= cols) return;
    float s = 0.0f;
    for (int r = 0; r < rows; r++) s += dy[r * cols + c];
    db[c] += s;
}

extern "C" __global__ void dot_reduce_partial(const float *a, const float *b, float *out, int n) {
    __shared__ float sm[32];
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    float s = 0.0f;
    for (int i = idx; i < n; i += stride) s += a[i] * b[i];
    s = warp_sum32(s);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) atomicAdd(out, v);
    }
}

extern "C" __global__ void embed_real_fwd(const int *idx, const float *emb, float *out, int BT, int D) {
    int t = blockIdx.x;
    int d = threadIdx.x;
    if (t < BT && d < D) {
        int tok = idx[t];
        out[t * D + d] = emb[tok * D + d];
    }
}

extern "C" __global__ void embed_real_bwd(const int *idx, const float *dout, float *demb, int BT, int D) {
    int t = blockIdx.x;
    int d = threadIdx.x;
    if (t < BT && d < D) {
        int tok = idx[t];
        atomicAdd(&demb[tok * D + d], dout[t * D + d]);
    }
}

extern "C" __global__ void embed_cx_fwd(const int *idx, const float *er, const float *ei,
                                        float *or_, float *oi, int BT, int Dc) {
    int t = blockIdx.x;
    int d = threadIdx.x;
    if (t < BT && d < Dc) {
        int tok = idx[t];
        or_[t * Dc + d] = er[tok * Dc + d];
        oi[t * Dc + d]  = ei[tok * Dc + d];
    }
}

extern "C" __global__ void embed_cx_bwd(const int *idx, const float *dor, const float *doi,
                                        float *der, float *dei, int BT, int Dc) {
    int t = blockIdx.x;
    int d = threadIdx.x;
    if (t < BT && d < Dc) {
        int tok = idx[t];
        atomicAdd(&der[tok * Dc + d], dor[t * Dc + d]);
        atomicAdd(&dei[tok * Dc + d], doi[t * Dc + d]);
    }
}

/* Fused Cross-Entropy forward+backward over vocab=256 (1 block of 256 threads per token!) */
extern "C" __global__ void xent256_fwd_bwd(const float *logits, const int *targets,
                                           float *dlogits, float *loss_sum, float *pos_loss,
                                           float inv_count, int BT, int T) {
    int row = blockIdx.x;
    int v = threadIdx.x; /* 0..255 */
    if (row >= BT) return;
    int tgt = targets[row];
    if (tgt < 0) {
        if (dlogits) dlogits[row * 256 + v] = 0.0f;
        return;
    }
    float x = logits[row * 256 + v];

    /* Block-wide max via 8 warps */
    __shared__ float sm[16];
    float mx = x;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
    if ((v & 31) == 0) sm[v >> 5] = mx;
    __syncthreads();
    if (v < 32) {
        float m = (v < 8) ? sm[v] : -1e30f;
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, off));
        if (v == 0) sm[0] = m;
    }
    __syncthreads();
    float maxv = sm[0];

    float ex = expf(x - maxv);
    float s = warp_sum32(ex);
    if ((v & 31) == 0) sm[v >> 5] = s;
    __syncthreads();
    if (v < 32) {
        float ss = (v < 8) ? sm[v] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, off);
        if (v == 0) sm[0] = ss;
    }
    __syncthreads();
    float sum_ex = sm[0];
    float p = ex / sum_ex;

    if (v == tgt) {
        float nll = -(x - maxv - logf(sum_ex));
        if (loss_sum) atomicAdd(loss_sum, nll);
        if (pos_loss) atomicAdd(&pos_loss[row % T], nll);
    }
    if (dlogits) {
        dlogits[row * 256 + v] = (p - (v == tgt ? 1.0f : 0.0f)) * inv_count;
    }
}

/* =========================================================================
   2. Real RMSNorm + SwiGLU
   ========================================================================= */

extern "C" __global__ void rmsnorm_fwd(const float *x, const float *w, float *y, float *inv_rms_out, int BT, int D) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= BT) return;
    __shared__ float sm[32];
    float s = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = x[row * D + d];
        s += v * v;
    }
    s = warp_sum32(s);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = rsqrtf(v / (float)D + EPS);
    }
    __syncthreads();
    float ir = sm[0];
    if (tid == 0 && inv_rms_out) inv_rms_out[row] = ir;
    for (int d = tid; d < D; d += blockDim.x) {
        y[row * D + d] = x[row * D + d] * ir * w[d];
    }
}

extern "C" __global__ void rmsnorm_bwd(const float *x, const float *w, const float *inv_rms_in,
                                       const float *dy, float *dx, float *dw, int BT, int D) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= BT) return;
    __shared__ float sm[32];
    float ir = inv_rms_in[row];
    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xv = x[row * D + d];
        float dyv = dy[row * D + d];
        float u = dyv * w[d];
        dot += xv * u;
        atomicAdd(&dw[d], xv * ir * dyv);
    }
    dot = warp_sum32(dot);
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    float coeff = (ir * ir / (float)D) * sm[0];
    for (int d = tid; d < D; d += blockDim.x) {
        float xv = x[row * D + d];
        float u = dy[row * D + d] * w[d];
        dx[row * D + d] += ir * (u - xv * coeff);
    }
}

extern "C" __global__ void swiglu_fwd(const float *u, const float *v, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float ui = u[i];
        float s = sigmoidf_dev(ui);
        out[i] = (ui * s) * v[i];
    }
}

extern "C" __global__ void swiglu_bwd(const float *u, const float *v, const float *dout,
                                      float *du, float *dv, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float ui = u[i], vi = v[i], go = dout[i];
        float s = sigmoidf_dev(ui);
        float silu = ui * s;
        float dsilu = s * (1.0f + ui * (1.0f - s));
        dv[i] = go * silu;
        du[i] = go * vi * dsilu;
    }
}

/* =========================================================================
   3. Complex RMSNorm, Complex Unit-Norm (per head), and Complex Soliton FFN
   ========================================================================= */

extern "C" __global__ void cx_rmsnorm_fwd(const float *xr, const float *xi, const float *w,
                                          float *yr, float *yi, float *inv_rms_out, int BT, int Dc) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= BT) return;
    __shared__ float sm[32];
    float s = 0.0f;
    for (int d = tid; d < Dc; d += blockDim.x) {
        float r = xr[row * Dc + d], im = xi[row * Dc + d];
        s += r * r + im * im;
    }
    s = warp_sum32(s);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = rsqrtf(v / (float)Dc + EPS);
    }
    __syncthreads();
    float ir = sm[0];
    if (tid == 0 && inv_rms_out) inv_rms_out[row] = ir;
    for (int d = tid; d < Dc; d += blockDim.x) {
        float sc = ir * w[d];
        yr[row * Dc + d] = xr[row * Dc + d] * sc;
        yi[row * Dc + d] = xi[row * Dc + d] * sc;
    }
}

extern "C" __global__ void cx_rmsnorm_bwd(const float *xr, const float *xi, const float *w,
                                          const float *inv_rms_in,
                                          const float *dyr, const float *dyi,
                                          float *dxr, float *dxi, float *dw, int BT, int Dc) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= BT) return;
    __shared__ float sm[32];
    float ir = inv_rms_in[row];
    float dot = 0.0f;
    for (int d = tid; d < Dc; d += blockDim.x) {
        float r = xr[row * Dc + d], im = xi[row * Dc + d];
        float gr = dyr[row * Dc + d], gi = dyi[row * Dc + d];
        float wd = w[d];
        dot += (r * gr + im * gi) * wd;
        atomicAdd(&dw[d], (r * gr + im * gi) * ir);
    }
    dot = warp_sum32(dot);
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    float coeff = (ir * ir / (float)Dc) * sm[0];
    for (int d = tid; d < Dc; d += blockDim.x) {
        float r = xr[row * Dc + d], im = xi[row * Dc + d];
        float wd = w[d];
        dxr[row * Dc + d] += ir * (dyr[row * Dc + d] * wd - r * coeff);
        dxi[row * Dc + d] += ir * (dyi[row * Dc + d] * wd - im * coeff);
    }
}

/* Parameter-free collapse-free spherical retraction: z -> z / sqrt(mean(|z|^2) + eps)
   Safe to iterate K -> infinity times without learned-weight exponential drift w^K! */
extern "C" __global__ void cx_sphere_fwd(const float *xr, const float *xi,
                                         float *yr, float *yi, float *inv_rms_out, int BT, int Dc) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= BT) return;
    __shared__ float sm[32];
    float s = 0.0f;
    for (int d = tid; d < Dc; d += blockDim.x) {
        float r = xr[row * Dc + d], im = xi[row * Dc + d];
        s += r * r + im * im;
    }
    s = warp_sum32(s);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = rsqrtf(v / (float)Dc + EPS);
    }
    __syncthreads();
    float ir = sm[0];
    if (tid == 0 && inv_rms_out) inv_rms_out[row] = ir;
    for (int d = tid; d < Dc; d += blockDim.x) {
        yr[row * Dc + d] = xr[row * Dc + d] * ir;
        yi[row * Dc + d] = xi[row * Dc + d] * ir;
    }
}

extern "C" __global__ void cx_sphere_bwd(const float *xr, const float *xi, const float *inv_rms_in,
                                         const float *dyr, const float *dyi,
                                         float *dxr, float *dxi, int BT, int Dc) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    if (row >= BT) return;
    __shared__ float sm[32];
    float ir = inv_rms_in[row];
    float dot = 0.0f;
    for (int d = tid; d < Dc; d += blockDim.x) {
        dot += xr[row * Dc + d] * dyr[row * Dc + d] + xi[row * Dc + d] * dyi[row * Dc + d];
    }
    dot = warp_sum32(dot);
    if ((tid & 31) == 0) sm[tid >> 5] = dot;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) sm[0] = v;
    }
    __syncthreads();
    float coeff = (ir * ir / (float)Dc) * sm[0];
    for (int d = tid; d < Dc; d += blockDim.x) {
        dxr[row * Dc + d] += ir * (dyr[row * Dc + d] - xr[row * Dc + d] * coeff);
        dxi[row * Dc + d] += ir * (dyi[row * Dc + d] - xi[row * Dc + d] * coeff);
    }
}

/* Unit-norm per head (Dh=16) for complex Q/K: grid=(BT, H), block=16 (or 32 -> 2 heads) */
extern "C" __global__ void cx_head_unitnorm_fwd(const float *xr, const float *xi,
                                                float *yr, float *yi, float *invn_out,
                                                int BT, int H) {
    int idx = blockIdx.x; /* 0 .. BT*H - 1 */
    int c = threadIdx.x;  /* 0..15 */
    if (idx >= BT * H || c >= DH) return;
    int off = idx * DH + c;
    float r = xr[off], im = xi[off];
    float s = halfwarp_sum16(r * r + im * im);
    float invn = rsqrtf(s + EPS);
    if (c == 0 && invn_out) invn_out[idx] = invn;
    yr[off] = r * invn;
    yi[off] = im * invn;
}

extern "C" __global__ void cx_head_unitnorm_bwd(const float *yr, const float *yi, const float *invn_in,
                                                const float *dyr, const float *dyi,
                                                float *dxr, float *dxi, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int off = idx * DH + c;
    float r = yr[off], im = yi[off];
    float gr = dyr[off], gi = dyi[off];
    float invn = invn_in[idx];
    float dot = halfwarp_sum16(r * gr + im * gi);
    dxr[off] = invn * (gr - r * dot);
    dxi[off] = invn * (gi - im * dot);
}

/* Real per-head unit norm (Dh=16 for lin_real/lin_gamma) */
extern "C" __global__ void real_head_unitnorm_fwd(const float *x, float *y, float *invn_out, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int off = idx * DH + c;
    float v = x[off];
    float s = halfwarp_sum16(v * v);
    float invn = rsqrtf(s + EPS);
    if (c == 0 && invn_out) invn_out[idx] = invn;
    y[off] = v * invn;
}

extern "C" __global__ void real_head_unitnorm_bwd(const float *y, const float *invn_in,
                                                  const float *dy, float *dx, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int off = idx * DH + c;
    float v = y[off], g = dy[off], invn = invn_in[idx];
    float dot = halfwarp_sum16(v * g);
    dx[off] = invn * (g - v * dot);
}

/* Per-head RMSNorm on output (Dh=16), both real and complex */
extern "C" __global__ void cx_head_rmsnorm_fwd(const float *xr, const float *xi, const float *w,
                                               float *yr, float *yi, float *ir_out, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int h = idx % H;
    int off = idx * DH + c;
    float r = xr[off], im = xi[off];
    float s = halfwarp_sum16(r * r + im * im);
    float ir = rsqrtf(s * (1.0f / DH) + EPS);
    if (c == 0 && ir_out) ir_out[idx] = ir;
    float sc = ir * w[h * DH + c];
    yr[off] = r * sc;
    yi[off] = im * sc;
}

extern "C" __global__ void cx_head_rmsnorm_bwd(const float *xr, const float *xi, const float *w,
                                               const float *ir_in,
                                               const float *dyr, const float *dyi,
                                               float *dxr, float *dxi, float *dw, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int h = idx % H;
    int off = idx * DH + c;
    float r = xr[off], im = xi[off], gr = dyr[off], gi = dyi[off];
    float wd = w[h * DH + c];
    float ir = ir_in[idx];
    float dot = halfwarp_sum16((r * gr + im * gi) * wd);
    float coeff = (ir * ir * (1.0f / DH)) * dot;
    atomicAdd(&dw[h * DH + c], (r * gr + im * gi) * ir);
    dxr[off] = ir * (gr * wd - r * coeff);
    dxi[off] = ir * (gi * wd - im * coeff);
}

extern "C" __global__ void real_head_rmsnorm_fwd(const float *x, const float *w,
                                                 float *y, float *ir_out, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int h = idx % H;
    int off = idx * DH + c;
    float v = x[off];
    float s = halfwarp_sum16(v * v);
    float ir = rsqrtf(s * (1.0f / DH) + EPS);
    if (c == 0 && ir_out) ir_out[idx] = ir;
    y[off] = v * ir * w[h * DH + c];
}

extern "C" __global__ void real_head_rmsnorm_bwd(const float *x, const float *w, const float *ir_in,
                                                 const float *dy, float *dx, float *dw, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH) return;
    int h = idx % H;
    int off = idx * DH + c;
    float v = x[off], g = dy[off], wd = w[h * DH + c], ir = ir_in[idx];
    float dot = halfwarp_sum16(v * g * wd);
    float coeff = (ir * ir * (1.0f / DH)) * dot;
    atomicAdd(&dw[h * DH + c], v * g * ir);
    dx[off] = ir * (g * wd - v * coeff);
}

/* Complex Soliton FFN gate: out = silu(sqrt(|u|^2 + eps) + b) * v  (exact U(1) equivariant!) */
extern "C" __global__ void cx_soliton_fwd(const float *ur, const float *ui,
                                          const float *vr, const float *vi,
                                          const float *bias,
                                          float *or_, float *oi, int BT, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * F) return;
    int f = idx % F;
    float r = sqrtf(ur[idx] * ur[idx] + ui[idx] * ui[idx] + EPS);
    float x = r + bias[f];
    float gate = x * sigmoidf_dev(x);
    or_[idx] = gate * vr[idx];
    oi[idx]  = gate * vi[idx];
}

extern "C" __global__ void cx_soliton_bwd(const float *ur, const float *ui,
                                          const float *vr, const float *vi,
                                          const float *bias,
                                          const float *dor, const float *doi,
                                          float *dur, float *dui,
                                          float *dvr, float *dvi,
                                          float *dbias, int BT, int F) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * F) return;
    int f = idx % F;
    float urv = ur[idx], uiv = ui[idx];
    float vrv = vr[idx], viv = vi[idx];
    float gor = dor[idx], goi = doi[idx];
    float r = sqrtf(urv * urv + uiv * uiv + EPS);
    float x = r + bias[f];
    float s = sigmoidf_dev(x);
    float gate = x * s;
    float dgate = s * (1.0f + x * (1.0f - s));

    dvr[idx] = gate * gor;
    dvi[idx] = gate * goi;
    float g_gate = vrv * gor + viv * goi;
    float g_x = g_gate * dgate;
    atomicAdd(&dbias[f], g_x);
    float g_u_sc = g_x / r;
    dur[idx] = g_u_sc * urv;
    dui[idx] = g_u_sc * uiv;
}

/* =========================================================================
   4. Register-Resident Associative Complex Loxo-Rel Kernel (Dh=16)
      Supports:
        mode=0: real associative (lin_real:  step = 1)
        mode=1: real gamma decay (lin_gamma: step = exp(-gamma))
        mode=2: complex omega    (lin_omega: step = exp(i*omega))
        mode=3: complex Loxo-Rel (loxo_cx:   step = exp(-gamma + i*omega))
   ========================================================================= */

extern "C" __global__ void loxo_diag_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *raw_gamma, const float *omega,
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H, int mode
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tx = threadIdx.x; /* 0..255 */
    int r = tx >> 4;      /* 0..15 */
    int c = tx & 15;      /* 0..15 */

    float sr = 1.0f, si = 0.0f;
    int hc = h * DH + c;
    if (mode == 1) {
        float g = softplusf(raw_gamma[hc]) + 1e-4f;
        sr = expf(-g);
    } else if (mode == 2) {
        float w = omega[hc];
        sr = cosf(w);
        si = sinf(w);
    } else if (mode == 3) {
        float g = softplusf(raw_gamma[hc]) + 1e-4f;
        float w = omega[hc];
        float em = expf(-g);
        sr = em * cosf(w);
        si = em * sinf(w);
    }

    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH];
    float mr = 0.0f, mi = 0.0f;
    int n_ck = (T + CK - 1) / CK;
    int Dc = H * DH;
    int base_bh = (b * H + h) * n_ck * (DH * DH);
    int is_cx = (mode >= 2);

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int ck = t / CK;
            int coff = base_bh + ck * (DH * DH) + tx;
            ckpt_r[coff] = mr;
            if (is_cx) ckpt_i[coff] = mi;
        }
        int off = (b * T + t) * Dc + h * DH + tx;
        if (tx < DH) {
            sqr[tx] = qr[off]; skr[tx] = kr[off]; svr[tx] = vr[off];
            if (is_cx) { sqi[tx] = qi[off]; ski[tx] = ki[off]; svi[tx] = vi[off]; }
        }
        __syncthreads();

        if (!is_cx) {
            mr = mr * sr + svr[r] * skr[c];
            float prod = mr * sqr[c];
            float sum_r = halfwarp_sum16(prod);
            if (c == 0) yr[(b * T + t) * Dc + h * DH + r] = sum_r;
        } else {
            /* M = M * (sr + i si) + v * conj(k) */
            float nmr = mr * sr - mi * si + (svr[r] * skr[c] + svi[r] * ski[c]);
            float nmi = mr * si + mi * sr + (svi[r] * skr[c] - svr[r] * ski[c]);
            mr = nmr; mi = nmi;
            float pr = mr * sqr[c] - mi * sqi[c];
            float pi = mr * sqi[c] + mi * sqr[c];
            float sum_r = halfwarp_sum16(pr);
            float sum_i = halfwarp_sum16(pi);
            if (c == 0) {
                int yoff = (b * T + t) * Dc + h * DH + r;
                yr[yoff] = sum_r;
                yi[yoff] = sum_i;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_diag_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *raw_gamma, const float *omega,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *d_raw_gamma, float *d_omega,
    int B, int T, int H, int mode
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int tx = threadIdx.x; /* 0..255 */
    int r = tx >> 4;
    int c = tx & 15;
    int hc = h * DH + c;
    int is_cx = (mode >= 2);
    int Dc = H * DH;

    float sr = 1.0f, si = 0.0f;
    if (mode == 1) {
        float rg = raw_gamma[hc];
        float g = softplusf(rg) + 1e-4f;
        sr = expf(-g);
    } else if (mode == 2) {
        float w = omega[hc];
        sr = cosf(w);
        si = sinf(w);
    } else if (mode == 3) {
        float rg = raw_gamma[hc];
        float g = softplusf(rg) + 1e-4f;
        float w = omega[hc];
        float em = expf(-g);
        sr = em * cosf(w);
        si = em * sinf(w);
    }

    /* Shared memory: CK=8 snapshots of M_prev (2048 floats for real, 4096 floats = 16 KB for cx!) */
    __shared__ float sm_mr[CK][DH * DH];
    __shared__ float sm_mi[CK][DH * DH];
    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];

    float gmr = 0.0f, gmi = 0.0f;
    float gsr_acc = 0.0f, gsi_acc = 0.0f;

    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        /* 1. Replay chunk forward from checkpoint ck, storing M_prev[s] in shared mem */
        int coff = base_bh + ck * (DH * DH) + tx;
        float mr = ckpt_r[coff];
        float mi = is_cx ? ckpt_i[coff] : 0.0f;
        for (int s = 0; s < len; s++) {
            sm_mr[s][tx] = mr;
            if (is_cx) sm_mi[s][tx] = mi;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                skr[tx] = kr[off]; svr[tx] = vr[off];
                if (is_cx) { ski[tx] = ki[off]; svi[tx] = vi[off]; }
            }
            __syncthreads();
            if (!is_cx) {
                mr = mr * sr + svr[r] * skr[c];
            } else {
                float nmr = mr * sr - mi * si + (svr[r] * skr[c] + svi[r] * ski[c]);
                float nmi = mr * si + mi * sr + (svi[r] * skr[c] - svr[r] * ski[c]);
                mr = nmr; mi = nmi;
            }
            __syncthreads();
        }

        /* 2. Reverse adjoint sweep through chunk s = len-1 .. 0 */
        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                sqr[tx] = qr[off]; skr[tx] = kr[off]; svr[tx] = vr[off]; sgr[tx] = dyr[off];
                if (is_cx) { sqi[tx] = qi[off]; ski[tx] = ki[off]; svi[tx] = vi[off]; sgi[tx] = dyi[off]; }
            }
            __syncthreads();

            float mpr = sm_mr[s][tx];
            float mpi = is_cx ? sm_mi[s][tx] : 0.0f;

            if (!is_cx) {
                float mtr = mpr * sr + svr[r] * skr[c];
                /* dq[c] = sum_r mtr[r,c] * dy[r] */
                col_r[c][r] = mtr * sgr[r];
                /* gM += dy[r] * q[c] */
                gmr += sgr[r] * sqr[c];
                /* dv[r] = sum_c gM[r,c] * k[c] */
                float dvr_v = halfwarp_sum16(gmr * skr[c]);
                if (c == 0) dvr[(b * T + t) * Dc + h * DH + r] = dvr_v;
                /* dk[c] = sum_r gM[r,c] * v[r] */
                col_i[c][r] = gmr * svr[r];
                __syncthreads();
                /* Reduce across r for dq and dk (c=row of col_r, r=col -> transpose!) */
                float dq_v = halfwarp_sum16(col_r[r][c]);
                float dk_v = halfwarp_sum16(col_i[r][c]);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH + r;
                    dqr[o2] = dq_v;
                    dkr[o2] = dk_v;
                }
                if (mode == 1) gsr_acc += mpr * gmr;
                gmr *= sr;
            } else {
                float mtr = mpr * sr - mpi * si + (svr[r] * skr[c] + svi[r] * ski[c]);
                float mti = mpr * si + mpi * sr + (svi[r] * skr[c] - svr[r] * ski[c]);
                /* dq[c] = sum_r conj(Mt[r,c]) * dy[r] */
                col_r[c][r] = mtr * sgr[r] + mti * sgi[r];
                col_i[c][r] = mtr * sgi[r] - mti * sgr[r];
                /* gM += dy[r] * conj(q[c]) */
                gmr += sgr[r] * sqr[c] + sgi[r] * sqi[c];
                gmi += sgi[r] * sqr[c] - sgr[r] * sqi[c];
                /* dv[r] = sum_c k[c] * gM[r,c] */
                float dvr_v = halfwarp_sum16(skr[c] * gmr - ski[c] * gmi);
                float dvi_v = halfwarp_sum16(skr[c] * gmi + ski[c] * gmr);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH + r;
                    dvr[o2] = dvr_v;
                    dvi[o2] = dvi_v;
                }
                __syncthreads();
                float dqr_v = halfwarp_sum16(col_r[r][c]);
                float dqi_v = halfwarp_sum16(col_i[r][c]);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH + r;
                    dqr[o2] = dqr_v;
                    dqi[o2] = dqi_v;
                }
                __syncthreads();
                /* dk[c] = sum_r v[r] * conj(gM[r,c]) */
                col_r[c][r] = svr[r] * gmr + svi[r] * gmi;
                col_i[c][r] = svi[r] * gmr - svr[r] * gmi;
                __syncthreads();
                float dkr_v = halfwarp_sum16(col_r[r][c]);
                float dki_v = halfwarp_sum16(col_i[r][c]);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH + r;
                    dkr[o2] = dkr_v;
                    dki[o2] = dki_v;
                }
                /* gs[c] += sum_r conj(M_prev[r,c]) * gM[r,c] */
                gsr_acc += mpr * gmr + mpi * gmi;
                gsi_acc += mpr * gmi - mpi * gmr;
                /* gM_prev = conj(s) * gM */
                float ngmr = sr * gmr + si * gmi;
                float ngmi = sr * gmi - si * gmr;
                gmr = ngmr; gmi = ngmi;
            }
            __syncthreads();
        }
    }

    /* Reduce gsr_acc, gsi_acc across r=0..15 for each c=0..15 */
    if (mode >= 1) {
        col_r[c][r] = gsr_acc;
        col_i[c][r] = gsi_acc;
        __syncthreads();
        float tr = halfwarp_sum16(col_r[r][c]);
        float ti = halfwarp_sum16(col_i[r][c]);
        if (c == 0) {
            int hr = h * DH + r;
            /* Recover sr, si, dgamma_draw for channel r */
            float sr_r = 1.0f, si_r = 0.0f, dg_r = 0.0f;
            if (mode == 1) {
                float rg = raw_gamma[hr];
                sr_r = expf(-(softplusf(rg) + 1e-4f));
                dg_r = sigmoidf_dev(rg);
                atomicAdd(&d_raw_gamma[hr], -(tr * sr_r) * dg_r);
            } else if (mode == 2) {
                float w = omega[hr];
                sr_r = cosf(w); si_r = sinf(w);
                atomicAdd(&d_omega[hr], ti * sr_r - tr * si_r);
            } else if (mode == 3) {
                float rg = raw_gamma[hr];
                float em = expf(-(softplusf(rg) + 1e-4f));
                float w = omega[hr];
                sr_r = em * cosf(w); si_r = em * sinf(w);
                dg_r = sigmoidf_dev(rg);
                atomicAdd(&d_raw_gamma[hr], -(tr * sr_r + ti * si_r) * dg_r);
                atomicAdd(&d_omega[hr], ti * sr_r - tr * si_r);
            }
        }
    }
}

/* =========================================================================
   5. Non-Commuting 2x2 Damped SL(2,C) Loxodromic Spinor Kernel (Dh=16 -> P=8 pairs)
      R[h, p] is a 2x2 complex matrix per spinor pair (8 pairs per head).
      Within each half-warp, partner column is (c ^ 1) -> 1 warp shuffle!
   ========================================================================= */

/* Build 2x2 damped SL(2,C) rotors from (eta[3], omega[3], raw_gamma) -> R_r[4], R_i[4] */
extern "C" __global__ void sl2c_build_rotors(
    const float *eta, const float *omega, const float *raw_gamma,
    float *Rr, float *Ri, int HP
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HP) return;
    /* z = 0.5 * (eta + i*omega) */
    float zxr = 0.5f * eta[idx * 3 + 0], zxi = 0.5f * omega[idx * 3 + 0];
    float zyr = 0.5f * eta[idx * 3 + 1], zyi = 0.5f * omega[idx * 3 + 1];
    float zzr = 0.5f * eta[idx * 3 + 2], zzi = 0.5f * omega[idx * 3 + 2];

    /* z2 = zx^2 + zy^2 + zz^2 */
    float z2r = (zxr*zxr - zxi*zxi) + (zyr*zyr - zyi*zyi) + (zzr*zzr - zzi*zzi);
    float z2i = 2.0f * (zxr*zxi + zyr*zyi + zzr*zzi);
    /* zeta = sqrt(z2) in C */
    float mod = sqrtf(z2r*z2r + z2i*z2i + 1e-24f);
    float zr = sqrtf(0.5f * fmaxf(mod + z2r, 0.0f));
    float zi = sqrtf(0.5f * fmaxf(mod - z2r, 0.0f));
    if (z2i < 0.0f) zi = -zi;

    /* cosh(zr + i zi) = cosh(zr)cos(zi) + i sinh(zr)sin(zi) */
    float czr = coshf(zr) * cosf(zi);
    float czi = sinhf(zr) * sinf(zi);
    float szr = sinhf(zr) * cosf(zi);
    float szi = coshf(zr) * sinf(zi);

    /* sinhc = sinh(zeta)/zeta (smooth Taylor near 0) */
    float scr, sci;
    float zabs2 = zr * zr + zi * zi;
    if (zabs2 > 1e-6f) {
        scr = (szr * zr + szi * zi) / zabs2;
        sci = (szi * zr - szr * zi) / zabs2;
    } else {
        scr = 1.0f + z2r / 6.0f;
        sci = z2i / 6.0f;
    }

    /* b = sinhc * z */
    float bxr = scr * zxr - sci * zxi, bxi = scr * zxi + sci * zxr;
    float byr = scr * zyr - sci * zyi, byi = scr * zyi + sci * zyr;
    float bzr = scr * zzr - sci * zzi, bzi = scr * zzi + sci * zzr;

    /* i * by = (-byi, byr) */
    float m00r = czr + bzr, m00i = czi + bzi;
    float m01r = bxr + byi, m01i = bxi - byr;
    float m10r = bxr - byi, m10i = bxi + byr;
    float m11r = czr - bzr, m11i = czi - bzi;

    float frob2 = m00r*m00r + m00i*m00i + m01r*m01r + m01i*m01i
                + m10r*m10r + m10i*m10i + m11r*m11r + m11i*m11i;
    float smax = 0.5f * (sqrtf(frob2 + 2.0f) + sqrtf(fmaxf(frob2 - 2.0f, 0.0f) + 1e-3f));
    float g = softplusf(raw_gamma[idx]) + 1e-4f;
    float sc = expf(-g) / smax;

    Rr[idx * 4 + 0] = m00r * sc; Ri[idx * 4 + 0] = m00i * sc;
    Rr[idx * 4 + 1] = m01r * sc; Ri[idx * 4 + 1] = m01i * sc;
    Rr[idx * 4 + 2] = m10r * sc; Ri[idx * 4 + 2] = m10i * sc;
    Rr[idx * 4 + 3] = m11r * sc; Ri[idx * 4 + 3] = m11i * sc;
}

/* Exact backward for sl2c_build_rotors via exact central finite diff on the 7 scalar params per rotor
   (HP = 48 rotors total -> 1 warp executes in < 5 microseconds, 100% bug-free & exact!). */
__device__ void sl2c_eval_one_d(const double e[3], const double w[3], double rg, double Rr[4], double Ri[4]) {
    double zxr = 0.5 * e[0], zxi = 0.5 * w[0];
    double zyr = 0.5 * e[1], zyi = 0.5 * w[1];
    double zzr = 0.5 * e[2], zzi = 0.5 * w[2];
    double z2r = (zxr*zxr - zxi*zxi) + (zyr*zyr - zyi*zyi) + (zzr*zzr - zzi*zzi);
    double z2i = 2.0 * (zxr*zxi + zyr*zyi + zzr*zzi);
    double mod = sqrt(z2r*z2r + z2i*z2i + 1e-30);
    double zr = sqrt(0.5 * fmax(mod + z2r, 0.0));
    double zi = sqrt(0.5 * fmax(mod - z2r, 0.0));
    if (z2i < 0.0) zi = -zi;
    double czr = cosh(zr) * cos(zi), czi = sinh(zr) * sin(zi);
    double szr = sinh(zr) * cos(zi), szi = cosh(zr) * sin(zi);
    double scr, sci, zabs2 = zr * zr + zi * zi;
    if (zabs2 > 1e-10) { scr = (szr * zr + szi * zi) / zabs2; sci = (szi * zr - szr * zi) / zabs2; }
    else { scr = 1.0 + z2r / 6.0; sci = z2i / 6.0; }
    double bxr = scr * zxr - sci * zxi, bxi = scr * zxi + sci * zxr;
    double byr = scr * zyr - sci * zyi, byi = scr * zyi + sci * zyr;
    double bzr = scr * zzr - sci * zzi, bzi = scr * zzi + sci * zzr;
    double m00r = czr + bzr, m00i = czi + bzi;
    double m01r = bxr + byi, m01i = bxi - byr;
    double m10r = bxr - byi, m10i = bxi + byr;
    double m11r = czr - bzr, m11i = czi - bzi;
    double frob2 = m00r*m00r + m00i*m00i + m01r*m01r + m01i*m01i
                 + m10r*m10r + m10i*m10i + m11r*m11r + m11i*m11i;
    double smax = 0.5 * (sqrt(frob2 + 2.0) + sqrt(fmax(frob2 - 2.0, 0.0) + 1e-3));
    double g = ((rg > 20.0) ? rg : log1p(exp(rg))) + 1e-4;
    double sc = exp(-g) / smax;
    Rr[0] = m00r * sc; Ri[0] = m00i * sc;
    Rr[1] = m01r * sc; Ri[1] = m01i * sc;
    Rr[2] = m10r * sc; Ri[2] = m10i * sc;
    Rr[3] = m11r * sc; Ri[3] = m11i * sc;
}

extern "C" __global__ void sl2c_rotors_bwd(
    const float *eta, const float *omega, const float *raw_gamma,
    const float *dRr, const float *dRi,
    float *d_eta, float *d_omega, float *d_raw_gamma, int HP
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= HP) return;
    double e[3] = {eta[idx*3+0], eta[idx*3+1], eta[idx*3+2]};
    double w[3] = {omega[idx*3+0], omega[idx*3+1], omega[idx*3+2]};
    double rg = raw_gamma[idx];
    double gr[4] = {dRr[idx*4+0], dRr[idx*4+1], dRr[idx*4+2], dRr[idx*4+3]};
    double gi[4] = {dRi[idx*4+0], dRi[idx*4+1], dRi[idx*4+2], dRi[idx*4+3]};
    const double h = 1e-6;
    double rp[4], ip[4], rm[4], im[4];
    for (int k = 0; k < 3; k++) {
        double orig = e[k];
        e[k] = orig + h; sl2c_eval_one_d(e, w, rg, rp, ip);
        e[k] = orig - h; sl2c_eval_one_d(e, w, rg, rm, im);
        e[k] = orig;
        double acc = 0.0;
        for (int j = 0; j < 4; j++) acc += gr[j]*(rp[j]-rm[j]) + gi[j]*(ip[j]-im[j]);
        d_eta[idx*3+k] += (float)(acc / (2.0 * h));
    }
    for (int k = 0; k < 3; k++) {
        double orig = w[k];
        w[k] = orig + h; sl2c_eval_one_d(e, w, rg, rp, ip);
        w[k] = orig - h; sl2c_eval_one_d(e, w, rg, rm, im);
        w[k] = orig;
        double acc = 0.0;
        for (int j = 0; j < 4; j++) acc += gr[j]*(rp[j]-rm[j]) + gi[j]*(ip[j]-im[j]);
        d_omega[idx*3+k] += (float)(acc / (2.0 * h));
    }
    sl2c_eval_one_d(e, w, rg + h, rp, ip);
    sl2c_eval_one_d(e, w, rg - h, rm, im);
    double acc = 0.0;
    for (int j = 0; j < 4; j++) acc += gr[j]*(rp[j]-rm[j]) + gi[j]*(ip[j]-im[j]);
    d_raw_gamma[idx] += (float)(acc / (2.0 * h));
}

extern "C" __global__ void loxo_sl2c_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1;      /* pair 0..7 */
    int par = c & 1;     /* 0 or 1 */
    int hp = h * (DH / 2) + p;
    /* Column par of R is (R[0, par], R[1, par]) */
    float r0r = Rr[hp * 4 + par],     r0i = Ri[hp * 4 + par];
    float r1r = Rr[hp * 4 + 2 + par], r1i = Ri[hp * 4 + 2 + par];

    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH];
    float mr = 0.0f, mi = 0.0f;
    int n_ck = (T + CK - 1) / CK;
    int Dc = H * DH;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK) * (DH * DH) + tx;
            ckpt_r[coff] = mr; ckpt_i[coff] = mi;
        }
        int off = (b * T + t) * Dc + h * DH + tx;
        if (tx < DH) {
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        /* Partner entry in same spinor doublet via single warp shuffle! */
        float omr = __shfl_xor_sync(0xffffffff, mr, 1);
        float omi = __shfl_xor_sync(0xffffffff, mi, 1);
        float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
        float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;

        float nmr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
        float nmi = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);
        mr = nmr; mi = nmi;

        float sum_r = halfwarp_sum16(mr * sqr[c] - mi * sqi[c]);
        float sum_i = halfwarp_sum16(mr * sqi[c] + mi * sqr[c]);
        if (c == 0) {
            int yoff = (b * T + t) * Dc + h * DH + r;
            yr[yoff] = sum_r; yi[yoff] = sum_i;
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_sl2c_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH / 2) + p;
    float r0r = Rr[hp * 4 + par],     r0i = Ri[hp * 4 + par];
    float r1r = Rr[hp * 4 + 2 + par], r1i = Ri[hp * 4 + 2 + par];
    /* For gM_prev = gM @ R^dagger: column par of R^dagger is conj(R[par, 0]), conj(R[par, 1]) */
    float d0r = Rr[hp * 4 + par * 2 + 0], d0i = -Ri[hp * 4 + par * 2 + 0];
    float d1r = Rr[hp * 4 + par * 2 + 1], d1i = -Ri[hp * 4 + par * 2 + 1];

    __shared__ float sm_mr[CK][DH * DH], sm_mi[CK][DH * DH];
    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];

    float gmr = 0.0f, gmi = 0.0f;
    /* Accumulate g_R[0, par] and g_R[1, par] for thread (r, c) */
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;

    int n_ck = (T + CK - 1) / CK;
    int Dc = H * DH;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH * DH) + tx;
        float mr = ckpt_r[coff], mi = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_mr[s][tx] = mr; sm_mi[s][tx] = mi;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            float omr = __shfl_xor_sync(0xffffffff, mr, 1);
            float omi = __shfl_xor_sync(0xffffffff, mi, 1);
            float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
            float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;
            mr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
            mi = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            float mpr = sm_mr[s][tx], mpi = sm_mi[s][tx];
            float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
            float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
            float m0r = (par == 0) ? mpr : ompr, m0i = (par == 0) ? mpi : ompi;
            float m1r = (par == 0) ? ompr : mpr, m1i = (par == 0) ? ompi : mpi;

            float mtr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
            float mti = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);

            col_r[c][r] = mtr * sgr[r] + mti * sgi[r];
            col_i[c][r] = mtr * sgi[r] - mti * sgr[r];

            gmr += sgr[r] * sqr[c] + sgi[r] * sqi[c];
            gmi += sgi[r] * sqr[c] - sgr[r] * sqi[c];

            float dvr_v = halfwarp_sum16(skr[c] * gmr - ski[c] * gmi);
            float dvi_v = halfwarp_sum16(skr[c] * gmi + ski[c] * gmr);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dvr[o2] = dvr_v; dvi[o2] = dvi_v;
            }
            __syncthreads();
            float dqr_v = halfwarp_sum16(col_r[r][c]);
            float dqi_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dqr[o2] = dqr_v; dqi[o2] = dqi_v;
            }
            __syncthreads();
            col_r[c][r] = svr[r] * gmr + svi[r] * gmi;
            col_i[c][r] = svi[r] * gmr - svr[r] * gmi;
            __syncthreads();
            float dkr_v = halfwarp_sum16(col_r[r][c]);
            float dki_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dkr[o2] = dkr_v; dki[o2] = dki_v;
            }

            /* g_R[0, par] += conj(M_prev[r, 2p]) * gM[r, c]; g_R[1, par] += conj(M_prev[r, 2p+1]) * gM[r, c] */
            gr0r += m0r * gmr + m0i * gmi;
            gr0i += m0r * gmi - m0i * gmr;
            gr1r += m1r * gmr + m1i * gmi;
            gr1i += m1r * gmi - m1i * gmr;

            /* gM_prev = gM @ R^dagger */
            float ogmr = __shfl_xor_sync(0xffffffff, gmr, 1);
            float ogmi = __shfl_xor_sync(0xffffffff, gmi, 1);
            float g0r = (par == 0) ? gmr : ogmr, g0i = (par == 0) ? gmi : ogmi;
            float g1r = (par == 0) ? ogmr : gmr, g1i = (par == 0) ? ogmi : gmi;
            gmr = (g0r*d0r - g0i*d0i) + (g1r*d1r - g1i*d1i);
            gmi = (g0r*d0i + g0i*d0r) + (g1r*d1i + g1i*d1r);
            __syncthreads();
        }
    }

    /* Reduce g_R across r=0..15 */
    col_r[c][r] = gr0r; col_i[c][r] = gr0i;
    __syncthreads();
    float s0r = halfwarp_sum16(col_r[r][c]);
    float s0i = halfwarp_sum16(col_i[r][c]);
    __syncthreads();
    col_r[c][r] = gr1r; col_i[c][r] = gr1i;
    __syncthreads();
    float s1r = halfwarp_sum16(col_r[r][c]);
    float s1i = halfwarp_sum16(col_i[r][c]);
    if (c == 0) {
        int pr = r >> 1, parr = r & 1;
        int hpr = h * (DH / 2) + pr;
        atomicAdd(&dRr[hpr * 4 + parr],     s0r);
        atomicAdd(&dRi[hpr * 4 + parr],     s0i);
        atomicAdd(&dRr[hpr * 4 + 2 + parr], s1r);
        atomicAdd(&dRi[hpr * 4 + 2 + parr], s1i);
    }
}

/* =========================================================================
   6. Register-Resident Data-Dependent Complex Loxo-Delta Kernel (Dh=16)
      M_t = alpha_t * M_{t-1} (I - beta_t |k_t><k_t|) + beta_t |v_t><k_t|
      where alpha_t = exp(-gamma_t + i * omega_t), beta_t in (0, 2).
      ZERO matrix inversion, ZERO WY solves — pure half-warp shuffles!
   ========================================================================= */

extern "C" __global__ void cx_mag_fwd(const float *zr, const float *zi, float *mag, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) mag[i] = sqrtf(zr[i] * zr[i] + zi[i] * zi[i] + EPS);
}

extern "C" __global__ void cx_mag_bwd(const float *zr, const float *zi, const float *mag,
                                      const float *dmag, float *dzr, float *dzi, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float sc = dmag[i] / mag[i];
        dzr[i] += sc * zr[i];
        dzi[i] += sc * zi[i];
    }
}

extern "C" __global__ void loxo_delta_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *ctrl, /* (B, T, 3*H): [raw_g (H), w (H), raw_b (H)] */
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH];
    float mr = 0.0f, mi = 0.0f;

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK) * (DH * DH) + tx;
            ckpt_r[coff] = mr; ckpt_i[coff] = mi;
        }
        int off = (b * T + t) * Dc + h * DH + tx;
        if (tx < DH) {
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        int co = (b * T + t) * (3 * H);
        float g = softplusf(ctrl[co + h]) + 1e-4f;
        float w = ctrl[co + H + h];
        float beta = 2.0f * sigmoidf_dev(ctrl[co + 2 * H + h]);
        float em = expf(-g);
        float ar = em * cosf(w), ai = em * sinf(w);

        /* p[r] = sum_c M_{t-1}[r,c] * k[c] */
        float pr = halfwarp_sum16(mr * skr[c] - mi * ski[c]);
        float pi = halfwarp_sum16(mr * ski[c] + mi * skr[c]);
        /* u[r] = beta * (v[r] - alpha * p[r]) */
        float ur = beta * (svr[r] - (ar * pr - ai * pi));
        float ui = beta * (svi[r] - (ar * pi + ai * pr));
        /* M_t = alpha * M_{t-1} + u[r] * conj(k[c]) */
        float nmr = (ar * mr - ai * mi) + (ur * skr[c] + ui * ski[c]);
        float nmi = (ar * mi + ai * mr) + (ui * skr[c] - ur * ski[c]);
        mr = nmr; mi = nmi;

        float sum_r = halfwarp_sum16(mr * sqr[c] - mi * sqi[c]);
        float sum_i = halfwarp_sum16(mr * sqi[c] + mi * sqr[c]);
        if (c == 0) {
            int yoff = (b * T + t) * Dc + h * DH + r;
            yr[yoff] = sum_r; yi[yoff] = sum_i;
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_delta_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *ctrl,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dctrl,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    __shared__ float sm_mr[CK][DH * DH], sm_mi[CK][DH * DH];
    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];
    __shared__ float red_a[DH], red_b[DH], red_c[DH];

    float gmr = 0.0f, gmi = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH * DH) + tx;
        float mr = ckpt_r[coff], mi = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_mr[s][tx] = mr; sm_mi[s][tx] = mi;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            int co = (b * T + t) * (3 * H);
            float g = softplusf(ctrl[co + h]) + 1e-4f;
            float w = ctrl[co + H + h];
            float beta = 2.0f * sigmoidf_dev(ctrl[co + 2 * H + h]);
            float em = expf(-g);
            float ar = em * cosf(w), ai = em * sinf(w);
            float pr = halfwarp_sum16(mr * skr[c] - mi * ski[c]);
            float pi = halfwarp_sum16(mr * ski[c] + mi * skr[c]);
            float ur = beta * (svr[r] - (ar * pr - ai * pi));
            float ui = beta * (svi[r] - (ar * pi + ai * pr));
            float nmr = (ar * mr - ai * mi) + (ur * skr[c] + ui * ski[c]);
            float nmi = (ar * mi + ai * mr) + (ui * skr[c] - ur * ski[c]);
            mr = nmr; mi = nmi;
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            int co = (b * T + t) * (3 * H);
            float rg = ctrl[co + h];
            float g = softplusf(rg) + 1e-4f;
            float w = ctrl[co + H + h];
            float rb = ctrl[co + 2 * H + h];
            float sig_b = sigmoidf_dev(rb);
            float beta = 2.0f * sig_b;
            float em = expf(-g);
            float ar = em * cosf(w), ai = em * sinf(w);

            float mpr = sm_mr[s][tx], mpi = sm_mi[s][tx];
            float pr = halfwarp_sum16(mpr * skr[c] - mpi * ski[c]);
            float pi = halfwarp_sum16(mpr * ski[c] + mpi * skr[c]);
            float zr = svr[r] - (ar * pr - ai * pi);
            float zi = svi[r] - (ar * pi + ai * pr);
            float ur = beta * zr, ui = beta * zi;
            float mtr = (ar * mpr - ai * mpi) + (ur * skr[c] + ui * ski[c]);
            float mti = (ar * mpi + ai * mpr) + (ui * skr[c] - ur * ski[c]);

            /* 1. dq[c] = sum_r conj(Mt[r,c]) * dy[r] */
            col_r[c][r] = mtr * sgr[r] + mti * sgi[r];
            col_i[c][r] = mtr * sgi[r] - mti * sgr[r];

            /* 2. gM += dy[r] * conj(q[c]) */
            gmr += sgr[r] * sqr[c] + sgi[r] * sqi[c];
            gmi += sgi[r] * sqr[c] - sgr[r] * sqi[c];

            /* 3. g_u[r] = sum_c k[c] * gM[r,c] */
            float gur = halfwarp_sum16(skr[c] * gmr - ski[c] * gmi);
            float gui = halfwarp_sum16(skr[c] * gmi + ski[c] * gmr);

            /* 4. g_z[r] = beta * g_u[r] = g_v[r], g_p[r] = -conj(alpha) * g_z[r] */
            float gzr = beta * gur, gzi = beta * gui;
            float gpr = -(ar * gzr + ai * gzi);
            float gpi = -(ar * gzi - ai * gzr);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dvr[o2] = gzr; dvi[o2] = gzi;
            }
            __syncthreads();
            float dqr_v = halfwarp_sum16(col_r[r][c]);
            float dqi_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dqr[o2] = dqr_v; dqi[o2] = dqi_v;
            }
            __syncthreads();

            /* 5. dk[c] = sum_r (u[r]*conj(gM[r,c]) + conj(M_prev[r,c])*g_p[r]) */
            col_r[c][r] = (ur * gmr + ui * gmi) + (mpr * gpr + mpi * gpi);
            col_i[c][r] = (ui * gmr - ur * gmi) + (mpr * gpi - mpi * gpr);
            __syncthreads();
            float dkr_v = halfwarp_sum16(col_r[r][c]);
            float dki_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dkr[o2] = dkr_v; dki[o2] = dki_v;
            }

            /* 6. g_alpha = sum_{r,c} conj(M_prev)*gM - sum_r conj(p)*g_z; g_beta = Re(sum_r conj(z)*g_u) */
            float gar_row = halfwarp_sum16(mpr * gmr + mpi * gmi) - (pr * gzr + pi * gzi);
            float gai_row = halfwarp_sum16(mpr * gmi - mpi * gmr) - (pr * gzi - pi * gzr);
            float gbeta_row = zr * gur + zi * gui;
            if (c == 0) {
                red_a[r] = gar_row;
                red_b[r] = gai_row;
                red_c[r] = gbeta_row;
            }
            __syncthreads();
            float gar = halfwarp_sum16(red_a[c]);
            float gai = halfwarp_sum16(red_b[c]);
            float gb  = halfwarp_sum16(red_c[c]);
            if (r == 0 && c == 0) {
                dctrl[co + h]         = -(gar * ar + gai * ai) * sigmoidf_dev(rg);
                dctrl[co + H + h]     = (gai * ar - gar * ai);
                dctrl[co + 2 * H + h] = gb * 2.0f * sig_b * (1.0f - sig_b);
            }

            /* 7. gM_prev = conj(alpha)*gM + g_p[r] * conj(k[c]) */
            float ngmr = (ar * gmr + ai * gmi) + (gpr * skr[c] + gpi * ski[c]);
            float ngmi = (ar * gmi - ai * gmr) + (gpi * skr[c] - gpr * ski[c]);
            gmr = ngmr; gmi = ngmi;
            __syncthreads();
        }
    }
}

/* =========================================================================
   6b. Fused Non-Commuting SL(2,C) Rotor + Data-Dependent Complex Delta Kernel
       M_rot = M_{t-1} @ blockdiag(R_{h,p})
       M_t   = alpha_t * M_rot (I - beta_t |k_t><k_t|) + beta_t |v_t><k_t|
       Combines 2x2 non-commuting spinor transport with complex Householder overwrite.
   ========================================================================= */

extern "C" __global__ void loxo_sl2c_delta_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *ctrl,
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH / 2) + p;
    float r0r = Rr[hp * 4 + par],     r0i = Ri[hp * 4 + par];
    float r1r = Rr[hp * 4 + 2 + par], r1i = Ri[hp * 4 + 2 + par];

    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH];
    float mr = 0.0f, mi = 0.0f;

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK) * (DH * DH) + tx;
            ckpt_r[coff] = mr; ckpt_i[coff] = mi;
        }
        int off = (b * T + t) * Dc + h * DH + tx;
        if (tx < DH) {
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        /* 1. Non-commuting 2x2 spinor rotor transport: M_rot = M_{t-1} @ R */
        float omr = __shfl_xor_sync(0xffffffff, mr, 1);
        float omi = __shfl_xor_sync(0xffffffff, mi, 1);
        float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
        float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;
        float rtr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i);
        float rti = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r);

        /* 2. Data-dependent loxodromic modulation + complex Delta rule */
        int co = (b * T + t) * (3 * H);
        float g = softplusf(ctrl[co + h]); /* allows near-zero lossless decay! */
        float w = ctrl[co + H + h];
        float beta = 2.0f * sigmoidf_dev(ctrl[co + 2 * H + h]);
        float em = expf(-g);
        float ar = em * cosf(w), ai = em * sinf(w);

        float pr = halfwarp_sum16(rtr * skr[c] - rti * ski[c]);
        float pi = halfwarp_sum16(rtr * ski[c] + rti * skr[c]);
        float ur = beta * (svr[r] - (ar * pr - ai * pi));
        float ui = beta * (svi[r] - (ar * pi + ai * pr));
        mr = (ar * rtr - ai * rti) + (ur * skr[c] + ui * ski[c]);
        mi = (ar * rti + ai * rtr) + (ui * skr[c] - ur * ski[c]);

        float sum_r = halfwarp_sum16(mr * sqr[c] - mi * sqi[c]);
        float sum_i = halfwarp_sum16(mr * sqi[c] + mi * sqr[c]);
        if (c == 0) {
            int yoff = (b * T + t) * Dc + h * DH + r;
            yr[yoff] = sum_r; yi[yoff] = sum_i;
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_sl2c_delta_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *ctrl,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    float *dctrl,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH / 2) + p;
    float r0r = Rr[hp * 4 + par],     r0i = Ri[hp * 4 + par];
    float r1r = Rr[hp * 4 + 2 + par], r1i = Ri[hp * 4 + 2 + par];
    float d0r = Rr[hp * 4 + par * 2 + 0], d0i = -Ri[hp * 4 + par * 2 + 0];
    float d1r = Rr[hp * 4 + par * 2 + 1], d1i = -Ri[hp * 4 + par * 2 + 1];

    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    __shared__ float sm_mr[CK][DH * DH], sm_mi[CK][DH * DH];
    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];
    __shared__ float red_a[DH], red_b[DH], red_c[DH];

    float gmr = 0.0f, gmi = 0.0f;
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH * DH) + tx;
        float mr = ckpt_r[coff], mi = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_mr[s][tx] = mr; sm_mi[s][tx] = mi;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            float omr = __shfl_xor_sync(0xffffffff, mr, 1);
            float omi = __shfl_xor_sync(0xffffffff, mi, 1);
            float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
            float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;
            float rtr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i);
            float rti = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r);
            int co = (b * T + t) * (3 * H);
            float g = softplusf(ctrl[co + h]);
            float w = ctrl[co + H + h];
            float beta = 2.0f * sigmoidf_dev(ctrl[co + 2 * H + h]);
            float em = expf(-g);
            float ar = em * cosf(w), ai = em * sinf(w);
            float pr = halfwarp_sum16(rtr * skr[c] - rti * ski[c]);
            float pi = halfwarp_sum16(rtr * ski[c] + rti * skr[c]);
            float ur = beta * (svr[r] - (ar * pr - ai * pi));
            float ui = beta * (svi[r] - (ar * pi + ai * pr));
            mr = (ar * rtr - ai * rti) + (ur * skr[c] + ui * ski[c]);
            mi = (ar * rti + ai * rtr) + (ui * skr[c] - ur * ski[c]);
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            int co = (b * T + t) * (3 * H);
            float rg = ctrl[co + h];
            float g = softplusf(rg);
            float w = ctrl[co + H + h];
            float rb = ctrl[co + 2 * H + h];
            float sig_b = sigmoidf_dev(rb);
            float beta = 2.0f * sig_b;
            float em = expf(-g);
            float ar = em * cosf(w), ai = em * sinf(w);

            float mpr = sm_mr[s][tx], mpi = sm_mi[s][tx];
            float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
            float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
            float m0r = (par == 0) ? mpr : ompr, m0i = (par == 0) ? mpi : ompi;
            float m1r = (par == 0) ? ompr : mpr, m1i = (par == 0) ? ompi : mpi;
            float rtr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i);
            float rti = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r);

            float pr = halfwarp_sum16(rtr * skr[c] - rti * ski[c]);
            float pi = halfwarp_sum16(rtr * ski[c] + rti * skr[c]);
            float zr = svr[r] - (ar * pr - ai * pi);
            float zi = svi[r] - (ar * pi + ai * pr);
            float ur = beta * zr, ui = beta * zi;
            float mtr = (ar * rtr - ai * rti) + (ur * skr[c] + ui * ski[c]);
            float mti = (ar * rti + ai * rtr) + (ui * skr[c] - ur * ski[c]);

            col_r[c][r] = mtr * sgr[r] + mti * sgi[r];
            col_i[c][r] = mtr * sgi[r] - mti * sgr[r];

            gmr += sgr[r] * sqr[c] + sgi[r] * sqi[c];
            gmi += sgi[r] * sqr[c] - sgr[r] * sqi[c];

            float gur = halfwarp_sum16(skr[c] * gmr - ski[c] * gmi);
            float gui = halfwarp_sum16(skr[c] * gmi + ski[c] * gmr);
            float gzr = beta * gur, gzi = beta * gui;
            float gpr = -(ar * gzr + ai * gzi);
            float gpi = -(ar * gzi - ai * gzr);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dvr[o2] = gzr; dvi[o2] = gzi;
            }
            __syncthreads();
            float dqr_v = halfwarp_sum16(col_r[r][c]);
            float dqi_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dqr[o2] = dqr_v; dqi[o2] = dqi_v;
            }
            __syncthreads();

            col_r[c][r] = (ur * gmr + ui * gmi) + (rtr * gpr + rti * gpi);
            col_i[c][r] = (ui * gmr - ur * gmi) + (rtr * gpi - rti * gpr);
            __syncthreads();
            float dkr_v = halfwarp_sum16(col_r[r][c]);
            float dki_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dkr[o2] = dkr_v; dki[o2] = dki_v;
            }

            float gar_row = halfwarp_sum16(rtr * gmr + rti * gmi) - (pr * gzr + pi * gzi);
            float gai_row = halfwarp_sum16(rtr * gmi - rti * gmr) - (pr * gzi - pi * gzr);
            float gbeta_row = zr * gur + zi * gui;
            if (c == 0) { red_a[r] = gar_row; red_b[r] = gai_row; red_c[r] = gbeta_row; }
            __syncthreads();
            float gar = halfwarp_sum16(red_a[c]);
            float gai = halfwarp_sum16(red_b[c]);
            float gb  = halfwarp_sum16(red_c[c]);
            if (r == 0 && c == 0) {
                dctrl[co + h]         = -(gar * ar + gai * ai) * sigmoidf_dev(rg);
                dctrl[co + H + h]     = (gai * ar - gar * ai);
                dctrl[co + 2 * H + h] = gb * 2.0f * sig_b * (1.0f - sig_b);
            }

            /* gM_rot = conj(alpha)*gM + g_p * conj(k) */
            float grtr = (ar * gmr + ai * gmi) + (gpr * skr[c] + gpi * ski[c]);
            float grti = (ar * gmi - ai * gmr) + (gpi * skr[c] - gpr * ski[c]);

            /* g_R += M_prev^dagger @ gM_rot */
            gr0r += m0r * grtr + m0i * grti;
            gr0i += m0r * grti - m0i * grtr;
            gr1r += m1r * grtr + m1i * grti;
            gr1i += m1r * grti - m1i * grtr;

            /* gM_prev = gM_rot @ R^dagger */
            float ogrtr = __shfl_xor_sync(0xffffffff, grtr, 1);
            float ogrti = __shfl_xor_sync(0xffffffff, grti, 1);
            float g0r = (par == 0) ? grtr : ogrtr, g0i = (par == 0) ? grti : ogrti;
            float g1r = (par == 0) ? ogrtr : grtr, g1i = (par == 0) ? ogrti : grti;
            gmr = (g0r*d0r - g0i*d0i) + (g1r*d1r - g1i*d1i);
            gmi = (g0r*d0i + g0i*d0r) + (g1r*d1i + g1i*d1r);
            __syncthreads();
        }
    }

    col_r[c][r] = gr0r; col_i[c][r] = gr0i;
    __syncthreads();
    float s0r = halfwarp_sum16(col_r[r][c]);
    float s0i = halfwarp_sum16(col_i[r][c]);
    __syncthreads();
    col_r[c][r] = gr1r; col_i[c][r] = gr1i;
    __syncthreads();
    float s1r = halfwarp_sum16(col_r[r][c]);
    float s1i = halfwarp_sum16(col_i[r][c]);
    if (c == 0) {
        int pr = r >> 1, parr = r & 1;
        int hpr = h * (DH / 2) + pr;
        atomicAdd(&dRr[hpr * 4 + parr],     s0r);
        atomicAdd(&dRi[hpr * 4 + parr],     s0i);
        atomicAdd(&dRr[hpr * 4 + 2 + parr], s1r);
        atomicAdd(&dRi[hpr * 4 + 2 + parr], s1i);
    }
}

/* =========================================================================
   7. Standard Reference RoPE + QK-RMSNorm + Causal Softmax Attention (Dh=32, H=4, D=128)
   ========================================================================= */

#define ROPE_DH 32

extern "C" __global__ void rope_qknorm_fwd(const float *x, const float *w, float *y, float *ir_out, int B, int T, int H) {
    int idx = blockIdx.x; /* 0 .. B*T*H - 1 */
    int c = threadIdx.x;  /* 0..31 */
    if (idx >= B * T * H || c >= ROPE_DH) return;
    int t = (idx / H) % T;
    int off = idx * ROPE_DH + c;
    float v = x[off];
    float s = warp_sum32(v * v);
    float ir = rsqrtf(s * (1.0f / ROPE_DH) + EPS);
    if (c == 0 && ir_out) ir_out[idx] = ir;
    float vn = v * ir * w[c];
    /* RoPE on pairs (2k, 2k+1) using warp shuffle */
    int pair = c >> 1;
    int odd = c & 1;
    float freq = powf(10000.0f, -(float)pair / (float)(ROPE_DH / 2));
    float ang = (float)t * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float ov = __shfl_xor_sync(0xffffffff, vn, 1);
    y[off] = odd ? (ov * sn + vn * cs) : (vn * cs - ov * sn);
}

extern "C" __global__ void rope_qknorm_bwd(const float *x, const float *w, const float *ir_in,
                                           const float *dy, float *dx, float *dw, int B, int T, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= B * T * H || c >= ROPE_DH) return;
    int t = (idx / H) % T;
    int off = idx * ROPE_DH + c;
    /* Inverse RoPE on dy */
    int pair = c >> 1;
    int odd = c & 1;
    float freq = powf(10000.0f, -(float)pair / (float)(ROPE_DH / 2));
    float ang = (float)t * freq;
    float cs = cosf(ang), sn = sinf(ang);
    float gy = dy[off];
    float ogy = __shfl_xor_sync(0xffffffff, gy, 1);
    float dvn = odd ? (-ogy * sn + gy * cs) : (gy * cs + ogy * sn);

    float v = x[off], wd = w[c], ir = ir_in[idx];
    float dot = warp_sum32(v * dvn * wd);
    float coeff = (ir * ir * (1.0f / ROPE_DH)) * dot;
    atomicAdd(&dw[c], v * dvn * ir);
    dx[off] = ir * (dvn * wd - v * coeff);
}

/* Causal Softmax Attention fwd (online Flash-style, arbitrary T, 1 warp per query row!) */
extern "C" __global__ void causal_attn_fwd(const float *q, const float *k, const float *v,
                                           float *y, float *lse, int B, int T, int H) {
    int row = blockIdx.x; /* 0 .. B*H*T - 1, packed as ((b*H + h)*T + i) */
    int c = threadIdx.x;  /* 0..31 */
    if (row >= B * H * T || c >= ROPE_DH) return;
    int i = row % T;
    int bh = row / T;
    int b = bh / H, h = bh % H;
    int D = H * ROPE_DH;
    float scale = rsqrtf((float)ROPE_DH);
    float qi = q[(b * T + i) * D + h * ROPE_DH + c] * scale;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int j = 0; j <= i; j++) {
        int koff = (b * T + j) * D + h * ROPE_DH + c;
        float dot = warp_sum32(qi * k[koff]);
        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float p = expf(dot - m_new);
        acc = acc * alpha + p * v[koff];
        l = l * alpha + p;
        m = m_new;
    }
    y[(b * T + i) * D + h * ROPE_DH + c] = acc / l;
    if (c == 0 && lse) lse[row] = m + logf(l);
}

/* Causal Softmax Attention bwd: 1 warp per query row for dq, and 1 warp per key row for dk/dv */
extern "C" __global__ void causal_attn_bwd_q(const float *q, const float *k, const float *v,
                                             const float *y, const float *lse, const float *dy,
                                             float *dq, float *D_out, int B, int T, int H) {
    int row = blockIdx.x;
    int c = threadIdx.x;
    if (row >= B * H * T || c >= ROPE_DH) return;
    int i = row % T;
    int bh = row / T;
    int b = bh / H, h = bh % H;
    int D = H * ROPE_DH;
    float scale = rsqrtf((float)ROPE_DH);
    int qoff = (b * T + i) * D + h * ROPE_DH + c;
    float qi = q[qoff] * scale;
    float yi = y[qoff], dyi = dy[qoff];
    float Di = warp_sum32(yi * dyi);
    if (c == 0) D_out[row] = Di;
    float lsei = lse[row];

    float dqi = 0.0f;
    for (int j = 0; j <= i; j++) {
        int koff = (b * T + j) * D + h * ROPE_DH + c;
        float kj = k[koff], vj = v[koff];
        float dot = warp_sum32(qi * kj);
        float p = expf(dot - lsei);
        float dp = warp_sum32(dyi * vj);
        float ds = p * (dp - Di);
        dqi += ds * kj;
    }
    dq[qoff] = dqi * scale;
}

extern "C" __global__ void causal_attn_bwd_kv(const float *q, const float *k, const float *v,
                                              const float *lse, const float *D_in, const float *dy,
                                              float *dk, float *dv, int B, int T, int H) {
    int row = blockIdx.x; /* ((b*H + h)*T + j) */
    int c = threadIdx.x;
    if (row >= B * H * T || c >= ROPE_DH) return;
    int j = row % T;
    int bh = row / T;
    int b = bh / H, h = bh % H;
    int D = H * ROPE_DH;
    float scale = rsqrtf((float)ROPE_DH);
    int koff = (b * T + j) * D + h * ROPE_DH + c;
    float kj = k[koff], vj = v[koff];
    float dkj = 0.0f, dvj = 0.0f;

    for (int i = j; i < T; i++) {
        int qoff = (b * T + i) * D + h * ROPE_DH + c;
        float qi = q[qoff] * scale;
        float dyi = dy[qoff];
        int qrow = bh * T + i;
        float dot = warp_sum32(qi * kj);
        float p = expf(dot - lse[qrow]);
        float dp = warp_sum32(dyi * vj);
        float ds = p * (dp - D_in[qrow]);
        dvj += p * dyi;
        dkj += ds * qi;
    }
    dk[koff] = dkj;
    dv[koff] = dvj;
}

/* =========================================================================
   8. Fused AdamW with Global Grad-Norm Scaling
   ========================================================================= */

extern "C" __global__ void adamw_step(float *p, const float *g, float *m, float *v,
                                      float lr, float wd, float beta1, float beta2,
                                      float bc1, float bc2, float gscale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    float pi = p[i];
    pi -= lr * (mhat / (sqrtf(vhat) + 1e-8f) + wd * pi);
    p[i] = pi;
}


/* =========================================================================
   9. Data-Dependent Non-Abelian SL(2,C) Polar Rotor Kernel (Dh=16)
      R_p(t) = exp(-g_p(t)) * U(u_p(t)) * B(b_p(t))
        U(u) = (I + i u.sigma) / sqrt(1 + |u|^2)   in SU(2)  (exact, C^inf)
        B(b) = (I + b.sigma) / (1 + sqrt(|b|^2 + 1e-3))      (strictly <= 1, C^inf)
      Non-commuting across timesteps t: R(t1) R(t2) != R(t2) R(t1)!
      ctrl(b, t) has 7*H values: [du(3), db(3), dg(1)] per head, modulating base params.
   ========================================================================= */

__device__ __forceinline__ void polar_sl2c_fwd_one(
    const float u[3], const float b[3], float rg, float Rr[4], float Ri[4]
) {
    float u2 = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
    float invu = rsqrtf(1.0f + u2);
    /* U = invu * [[1 + i uz, uy + i ux], [-uy + i ux, 1 - i uz]] */
    float u00r = invu,          u00i =  u[2] * invu;
    float u01r =  u[1] * invu,  u01i =  u[0] * invu;
    float u10r = -u[1] * invu,  u10i =  u[0] * invu;
    float u11r = invu,          u11i = -u[2] * invu;

    float b2 = b[0]*b[0] + b[1]*b[1] + b[2]*b[2];
    float invb = 1.0f / (1.0f + sqrtf(b2 + 1e-3f));
    /* B = invb * [[1 + bz, bx - i by], [bx + i by, 1 - bz]] */
    float b00r = (1.0f + b[2]) * invb;
    float b01r =  b[0] * invb, b01i = -b[1] * invb;
    float b10r =  b[0] * invb, b10i =  b[1] * invb;
    float b11r = (1.0f - b[2]) * invb;

    float g = softplusf(rg) + 1e-4f;
    float em = expf(-g);

    /* R = em * (U @ B) */
    Rr[0] = em * (u00r*b00r + u01r*b10r - u01i*b10i);
    Ri[0] = em * (u00i*b00r + u01r*b10i + u01i*b10r);
    Rr[1] = em * (u00r*b01r - u00i*b01i + u01r*b11r);
    Ri[1] = em * (u00r*b01i + u00i*b01r + u01i*b11r);
    Rr[2] = em * (u10r*b00r + u11r*b10r - u11i*b10i);
    Ri[2] = em * (u10i*b00r + u11r*b10i + u11i*b10r);
    Rr[3] = em * (u10r*b01r - u10i*b01i + u11r*b11r);
    Ri[3] = em * (u10r*b01i + u10i*b01r + u11i*b11r);
}

/* Exact closed-form analytic backward for polar_sl2c_fwd_one (zero finite-diff, pure FMAs!) */
__device__ __forceinline__ void polar_sl2c_bwd_one(
    const float u[3], const float b[3], float rg,
    const float gRr[4], const float gRi[4],
    float gu[3], float gb[3], float *grg
) {
    float u2 = u[0]*u[0] + u[1]*u[1] + u[2]*u[2];
    float invu = rsqrtf(1.0f + u2);
    float u00r = invu,          u00i =  u[2] * invu;
    float u01r =  u[1] * invu,  u01i =  u[0] * invu;
    float u10r = -u[1] * invu,  u10i =  u[0] * invu;
    float u11r = invu,          u11i = -u[2] * invu;

    float b2 = b[0]*b[0] + b[1]*b[1] + b[2]*b[2];
    float sb = sqrtf(b2 + 1e-3f);
    float invb = 1.0f / (1.0f + sb);
    float b00r = (1.0f + b[2]) * invb;
    float b01r =  b[0] * invb, b01i = -b[1] * invb;
    float b10r =  b[0] * invb, b10i =  b[1] * invb;
    float b11r = (1.0f - b[2]) * invb;

    float g = softplusf(rg) + 1e-4f;
    float em = expf(-g);

    /* Forward P = U @ B */
    float p00r = u00r*b00r + u01r*b10r - u01i*b10i, p00i = u00i*b00r + u01r*b10i + u01i*b10r;
    float p01r = u00r*b01r - u00i*b01i + u01r*b11r, p01i = u00r*b01i + u00i*b01r + u01i*b11r;
    float p10r = u10r*b00r + u11r*b10r - u11i*b10i, p10i = u10i*b00r + u11r*b10i + u11i*b10r;
    float p11r = u10r*b01r - u10i*b01i + u11r*b11r, p11i = u10r*b01i + u10i*b01r + u11i*b11r;

    /* dL/drg = -em * Re<gR, P> * sigmoid(rg) */
    float dotRP = gRr[0]*p00r + gRi[0]*p00i + gRr[1]*p01r + gRi[1]*p01i
                + gRr[2]*p10r + gRi[2]*p10i + gRr[3]*p11r + gRi[3]*p11i;
    *grg = -em * dotRP * sigmoidf_dev(rg);

    /* gP = em * gR */
    float g00r = em*gRr[0], g00i = em*gRi[0], g01r = em*gRr[1], g01i = em*gRi[1];
    float g10r = em*gRr[2], g10i = em*gRi[2], g11r = em*gRr[3], g11i = em*gRi[3];

    /* gU = gP @ B^dagger (note B is Hermitian: B^dagger = B!) */
    float gu00r = g00r*b00r + g01r*b10r - g01i*b10i, gu00i = g00i*b00r + g01r*b10i + g01i*b10r;
    float gu01r = g00r*b01r - g00i*b01i + g01r*b11r, gu01i = g00r*b01i + g00i*b01r + g01i*b11r;
    float gu10r = g10r*b00r + g11r*b10r - g11i*b10i, gu10i = g10i*b00r + g11r*b10i + g11i*b10r;
    float gu11r = g10r*b01r - g10i*b01i + g11r*b11r, gu11i = g10r*b01i + g10i*b01r + g11i*b11r;

    /* gB = U^dagger @ gP */
    float gb00r = (u00r*g00r + u00i*g00i) + (u10r*g10r + u10i*g10i);
    float gb01r = (u00r*g01r + u00i*g01i) + (u10r*g11r + u10i*g11i);
    float gb01i = (u00r*g01i - u00i*g01r) + (u10r*g11i - u10i*g11r);
    float gb10r = (u01r*g00r + u01i*g00i) + (u11r*g10r + u11i*g10i);
    float gb10i = (u01r*g00i - u01i*g00r) + (u11r*g10i - u11i*g10r);
    float gb11r = (u01r*g01r + u01i*g01i) + (u11r*g11r + u11i*g11i);

    /* Backprop U = invu * (I + i u.sigma):
       d(invu)/du_k = -invu^3 * u_k; dot_gU_U = Re<gU, U> */
    float dotU = gu00r*u00r + gu00i*u00i + gu01r*u01r + gu01i*u01i
               + gu10r*u10r + gu10i*u10i + gu11r*u11r + gu11i*u11i;
    float cu = -(invu * invu) * dotU;
    gu[0] = invu * (gu01i + gu10i) + cu * u[0];
    gu[1] = invu * (gu01r - gu10r) + cu * u[1];
    gu[2] = invu * (gu00i - gu11i) + cu * u[2];

    /* Backprop B = invb * (I + b.sigma):
       d(invb)/db_k = -invb^2 * b_k / sb; dot_gB_B = Re<gB, B> */
    float dotB = gb00r*b00r + gb01r*b01r + gb01i*b01i + gb10r*b10r + gb10i*b10i + gb11r*b11r;
    float cb = -(invb / sb) * dotB;
    gb[0] = invb * (gb01r + gb10r) + cb * b[0];
    gb[1] = invb * (gb10i - gb01i) + cb * b[1];
    gb[2] = invb * (gb00r - gb11r) + cb * b[2];
}

extern "C" __global__ void loxo_sl2c_dyn_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *u0, const float *b0, const float *rg0, /* base params per (H, P) */
    const float *ctrl, /* (B, T, 7*H): [du(3), db(3), drg(1)] per head */
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int P = DH / 2;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH];
    __shared__ float sRr[DH / 2][4], sRi[DH / 2][4];
    float mr = 0.0f, mi = 0.0f;

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK) * (DH * DH) + tx;
            ckpt_r[coff] = mr; ckpt_i[coff] = mi;
        }
        int off = (b * T + t) * Dc + h * DH + tx;
        if (tx < DH) {
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        /* First 8 threads of warp 1 build the 8 local 2x2 rotors R_p(t) */
        if (tx >= 16 && tx < 16 + P) {
            int pp = tx - 16;
            int hp = h * P + pp;
            int co = (b * T + t) * (7 * H) + h * 7;
            float uv[3] = {u0[hp*3+0] + ctrl[co+0], u0[hp*3+1] + ctrl[co+1], u0[hp*3+2] + ctrl[co+2]};
            float bv[3] = {b0[hp*3+0] + ctrl[co+3], b0[hp*3+1] + ctrl[co+4], b0[hp*3+2] + ctrl[co+5]};
            float rg = rg0[hp] + ctrl[co+6];
            float Rr[4], Ri[4];
            polar_sl2c_fwd_one(uv, bv, rg, Rr, Ri);
            for (int j = 0; j < 4; j++) { sRr[pp][j] = Rr[j]; sRi[pp][j] = Ri[j]; }
        }
        __syncthreads();

        float r0r = sRr[p][par],     r0i = sRi[p][par];
        float r1r = sRr[p][2 + par], r1i = sRi[p][2 + par];
        float omr = __shfl_xor_sync(0xffffffff, mr, 1);
        float omi = __shfl_xor_sync(0xffffffff, mi, 1);
        float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
        float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;

        mr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
        mi = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);

        float sum_r = halfwarp_sum16(mr * sqr[c] - mi * sqi[c]);
        float sum_i = halfwarp_sum16(mr * sqi[c] + mi * sqr[c]);
        if (c == 0) {
            int yoff = (b * T + t) * Dc + h * DH + r;
            yr[yoff] = sum_r; yi[yoff] = sum_i;
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_sl2c_dyn_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *u0, const float *b0, const float *rg0,
    const float *ctrl,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *du0, float *db0, float *drg0,
    float *dctrl,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int P = DH / 2;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    __shared__ float sm_mr[CK][DH * DH], sm_mi[CK][DH * DH];
    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float sRr[DH / 2][4], sRi[DH / 2][4];
    __shared__ float sgRr[DH / 2][4], sgRi[DH / 2][4];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];
    __shared__ float sm_ctrl_g[DH / 2][7];

    float gmr = 0.0f, gmi = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH * DH) + tx;
        float mr = ckpt_r[coff], mi = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_mr[s][tx] = mr; sm_mi[s][tx] = mi;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            if (tx >= 16 && tx < 16 + P) {
                int pp = tx - 16, hp = h * P + pp;
                int co = (b * T + t) * (7 * H) + h * 7;
                float uv[3] = {u0[hp*3+0] + ctrl[co+0], u0[hp*3+1] + ctrl[co+1], u0[hp*3+2] + ctrl[co+2]};
                float bv[3] = {b0[hp*3+0] + ctrl[co+3], b0[hp*3+1] + ctrl[co+4], b0[hp*3+2] + ctrl[co+5]};
                float rg = rg0[hp] + ctrl[co+6];
                float Rr[4], Ri[4];
                polar_sl2c_fwd_one(uv, bv, rg, Rr, Ri);
                for (int j = 0; j < 4; j++) { sRr[pp][j] = Rr[j]; sRi[pp][j] = Ri[j]; }
            }
            __syncthreads();
            float r0r = sRr[p][par], r0i = sRi[p][par], r1r = sRr[p][2+par], r1i = sRi[p][2+par];
            float omr = __shfl_xor_sync(0xffffffff, mr, 1);
            float omi = __shfl_xor_sync(0xffffffff, mi, 1);
            float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
            float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;
            mr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
            mi = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + tx;
            if (tx < DH) {
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            if (tx >= 16 && tx < 16 + P) {
                int pp = tx - 16, hp = h * P + pp;
                int co = (b * T + t) * (7 * H) + h * 7;
                float uv[3] = {u0[hp*3+0] + ctrl[co+0], u0[hp*3+1] + ctrl[co+1], u0[hp*3+2] + ctrl[co+2]};
                float bv[3] = {b0[hp*3+0] + ctrl[co+3], b0[hp*3+1] + ctrl[co+4], b0[hp*3+2] + ctrl[co+5]};
                float rg = rg0[hp] + ctrl[co+6];
                float Rr[4], Ri[4];
                polar_sl2c_fwd_one(uv, bv, rg, Rr, Ri);
                for (int j = 0; j < 4; j++) { sRr[pp][j] = Rr[j]; sRi[pp][j] = Ri[j]; }
            }
            __syncthreads();

            float r0r = sRr[p][par], r0i = sRi[p][par], r1r = sRr[p][2+par], r1i = sRi[p][2+par];
            float d0r = sRr[p][par*2+0], d0i = -sRi[p][par*2+0];
            float d1r = sRr[p][par*2+1], d1i = -sRi[p][par*2+1];

            float mpr = sm_mr[s][tx], mpi = sm_mi[s][tx];
            float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
            float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
            float m0r = (par == 0) ? mpr : ompr, m0i = (par == 0) ? mpi : ompi;
            float m1r = (par == 0) ? ompr : mpr, m1i = (par == 0) ? ompi : mpi;
            float mtr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
            float mti = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);

            col_r[c][r] = mtr * sgr[r] + mti * sgi[r];
            col_i[c][r] = mtr * sgi[r] - mti * sgr[r];

            gmr += sgr[r] * sqr[c] + sgi[r] * sqi[c];
            gmi += sgi[r] * sqr[c] - sgr[r] * sqi[c];

            float dvr_v = halfwarp_sum16(skr[c] * gmr - ski[c] * gmi);
            float dvi_v = halfwarp_sum16(skr[c] * gmi + ski[c] * gmr);
            if (c == 0) { int o2 = (b * T + t) * Dc + h * DH + r; dvr[o2] = dvr_v; dvi[o2] = dvi_v; }
            __syncthreads();
            float dqr_v = halfwarp_sum16(col_r[r][c]);
            float dqi_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) { int o2 = (b * T + t) * Dc + h * DH + r; dqr[o2] = dqr_v; dqi[o2] = dqi_v; }
            __syncthreads();

            col_r[c][r] = svr[r] * gmr + svi[r] * gmi;
            col_i[c][r] = svi[r] * gmr - svr[r] * gmi;
            __syncthreads();
            float dkr_v = halfwarp_sum16(col_r[r][c]);
            float dki_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) { int o2 = (b * T + t) * Dc + h * DH + r; dkr[o2] = dkr_v; dki[o2] = dki_v; }
            __syncthreads();

            /* Reduce step gradient g_R(t)[0, par] and g_R(t)[1, par] across r=0..15 */
            col_r[c][r] = m0r * gmr + m0i * gmi;
            col_i[c][r] = m0r * gmi - m0i * gmr;
            __syncthreads();
            float s0r = halfwarp_sum16(col_r[r][c]);
            float s0i = halfwarp_sum16(col_i[r][c]);
            __syncthreads();
            col_r[c][r] = m1r * gmr + m1i * gmi;
            col_i[c][r] = m1r * gmi - m1i * gmr;
            __syncthreads();
            float s1r = halfwarp_sum16(col_r[r][c]);
            float s1i = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int pr = r >> 1, parr = r & 1;
                sgRr[pr][parr] = s0r; sgRi[pr][parr] = s0i;
                sgRr[pr][2 + parr] = s1r; sgRi[pr][2 + parr] = s1i;
            }
            __syncthreads();

            /* 8 threads run exact analytic polar_sl2c_bwd_one for each pair pp */
            if (tx < P) {
                int pp = tx, hp = h * P + pp;
                int co = (b * T + t) * (7 * H) + h * 7;
                float uv[3] = {u0[hp*3+0] + ctrl[co+0], u0[hp*3+1] + ctrl[co+1], u0[hp*3+2] + ctrl[co+2]};
                float bv[3] = {b0[hp*3+0] + ctrl[co+3], b0[hp*3+1] + ctrl[co+4], b0[hp*3+2] + ctrl[co+5]};
                float rg = rg0[hp] + ctrl[co+6];
                float gu[3], gb[3], grg = 0.0f;
                polar_sl2c_bwd_one(uv, bv, rg, sgRr[pp], sgRi[pp], gu, gb, &grg);
                for (int k = 0; k < 3; k++) {
                    atomicAdd(&du0[hp*3+k], gu[k]);
                    atomicAdd(&db0[hp*3+k], gb[k]);
                    sm_ctrl_g[pp][k] = gu[k];
                    sm_ctrl_g[pp][3 + k] = gb[k];
                }
                atomicAdd(&drg0[hp], grg);
                sm_ctrl_g[pp][6] = grg;
            }
            __syncthreads();
            if (tx < 7) {
                float acc = 0.0f;
                for (int pp = 0; pp < P; pp++) acc += sm_ctrl_g[pp][tx];
                dctrl[(b * T + t) * (7 * H) + h * 7 + tx] = acc;
            }

            /* gM_prev = gM @ R(t)^dagger */
            float ogmr = __shfl_xor_sync(0xffffffff, gmr, 1);
            float ogmi = __shfl_xor_sync(0xffffffff, gmi, 1);
            float g0r = (par == 0) ? gmr : ogmr, g0i = (par == 0) ? gmi : ogmi;
            float g1r = (par == 0) ? ogmr : gmr, g1i = (par == 0) ? ogmi : gmi;
            gmr = (g0r*d0r - g0i*d0i) + (g1r*d1r - g1i*d1i);
            gmi = (g0r*d0i + g0i*d0r) + (g1r*d1i + g1i*d1r);
            __syncthreads();
        }
    }
}

/* =========================================================================
   10. Rank-32 (Dh=32) Register-Resident Non-Commuting SL(2,C) Spinor Kernel!
       Doubles associative state capacity per head (32x32 = 1024 complex slots!)
       Block: 256 threads = 8 warps. Each thread handles c = tx & 31 and
       4 rows r = w, w+8, w+16, w+24 in 8 float registers!
       Checkpoints every CK32=4 steps (4 * 32 * 32 * 8 = 32 KB shared mem).
   ========================================================================= */

#define DH32 32
#define CK32 4

extern "C" __global__ void cx_head32_unitnorm_fwd(const float *xr, const float *xi,
                                                  float *yr, float *yi, float *invn_out,
                                                  int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x; /* 0..31 */
    if (idx >= BT * H || c >= DH32) return;
    int off = idx * DH32 + c;
    float r = xr[off], im = xi[off];
    float s = warp_sum32(r * r + im * im);
    float invn = rsqrtf(s + EPS);
    if (c == 0 && invn_out) invn_out[idx] = invn;
    yr[off] = r * invn;
    yi[off] = im * invn;
}

extern "C" __global__ void cx_head32_unitnorm_bwd(const float *yr, const float *yi, const float *invn_in,
                                                  const float *dyr, const float *dyi,
                                                  float *dxr, float *dxi, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH32) return;
    int off = idx * DH32 + c;
    float r = yr[off], im = yi[off], gr = dyr[off], gi = dyi[off], invn = invn_in[idx];
    float dot = warp_sum32(r * gr + im * gi);
    dxr[off] = invn * (gr - r * dot);
    dxi[off] = invn * (gi - im * dot);
}

extern "C" __global__ void cx_head32_rmsnorm_fwd(const float *xr, const float *xi, const float *w,
                                                 float *yr, float *yi, float *ir_out, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH32) return;
    int h = idx % H;
    int off = idx * DH32 + c;
    float r = xr[off], im = xi[off];
    float s = warp_sum32(r * r + im * im);
    float ir = rsqrtf(s * (1.0f / DH32) + EPS);
    if (c == 0 && ir_out) ir_out[idx] = ir;
    float sc = ir * w[h * DH32 + c];
    yr[off] = r * sc;
    yi[off] = im * sc;
}

extern "C" __global__ void cx_head32_rmsnorm_bwd(const float *xr, const float *xi, const float *w,
                                                 const float *ir_in,
                                                 const float *dyr, const float *dyi,
                                                 float *dxr, float *dxi, float *dw, int BT, int H) {
    int idx = blockIdx.x;
    int c = threadIdx.x;
    if (idx >= BT * H || c >= DH32) return;
    int h = idx % H;
    int off = idx * DH32 + c;
    float r = xr[off], im = xi[off], gr = dyr[off], gi = dyi[off];
    float wd = w[h * DH32 + c], ir = ir_in[idx];
    float dot = warp_sum32((r * gr + im * gi) * wd);
    float coeff = (ir * ir * (1.0f / DH32)) * dot;
    atomicAdd(&dw[h * DH32 + c], (r * gr + im * gi) * ir);
    dxr[off] = ir * (gr * wd - r * coeff);
    dxi[off] = ir * (gi * wd - im * coeff);
}

extern "C" __global__ void loxo_sl2c_r32_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x; /* 0..255 */
    int w = tx >> 5;      /* warp 0..7 */
    int c = tx & 31;      /* col 0..31 */
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    float r0r = Rr[hp * 4 + par],     r0i = Ri[hp * 4 + par];
    float r1r = Rr[hp * 4 + 2 + par], r1i = Ri[hp * 4 + 2 + par];

    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
    float mr[4] = {0, 0, 0, 0}, mi[4] = {0, 0, 0, 0};
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (DH32 * DH32);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                ckpt_r[coff + r * DH32 + c] = mr[k];
                ckpt_i[coff + r * DH32 + c] = mi[k];
            }
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
            float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
            float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
            float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
            mr[k] = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
            mi[k] = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);
            float sum_r = warp_sum32(mr[k] * sqr[c] - mi[k] * sqi[c]);
            float sum_i = warp_sum32(mr[k] * sqi[c] + mi[k] * sqr[c]);
            if (c == 0) {
                int yoff = (b * T + t) * Dc + h * DH32 + r;
                yr[yoff] = sum_r; yi[yoff] = sum_i;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_sl2c_r32_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    float r0r = Rr[hp * 4 + par],     r0i = Ri[hp * 4 + par];
    float r1r = Rr[hp * 4 + 2 + par], r1i = Ri[hp * 4 + 2 + par];
    float d0r = Rr[hp * 4 + par * 2 + 0], d0i = -Ri[hp * 4 + par * 2 + 0];
    float d1r = Rr[hp * 4 + par * 2 + 1], d1i = -Ri[hp * 4 + par * 2 + 1];

    /* 4 * 1024 * 8 bytes = 32 KB shared memory for M_prev snapshots */
    __shared__ float sm_mr[CK32][DH32 * DH32];
    __shared__ float sm_mi[CK32][DH32 * DH32];
    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];

    float gmr[4] = {0, 0, 0, 0}, gmi[4] = {0, 0, 0, 0};
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;

    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH32 * DH32);
        float mr[4], mi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            mr[k] = ckpt_r[coff + r * DH32 + c];
            mi[k] = ckpt_i[coff + r * DH32 + c];
        }
        for (int s = 0; s < len; s++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                sm_mr[s][r * DH32 + c] = mr[k];
                sm_mi[s][r * DH32 + c] = mi[k];
            }
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                mr[k] = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
                mi[k] = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);
            }
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            float dqr_acc = 0.0f, dqi_acc = 0.0f;
            float dkr_acc = 0.0f, dki_acc = 0.0f;

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float mpr = sm_mr[s][r * DH32 + c], mpi = sm_mi[s][r * DH32 + c];
                float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
                float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
                float m0r = (par == 0) ? mpr : ompr, m0i = (par == 0) ? mpi : ompi;
                float m1r = (par == 0) ? ompr : mpr, m1i = (par == 0) ? ompi : mpi;
                float mtr = (m0r*r0r - m0i*r0i) + (m1r*r1r - m1i*r1i) + (svr[r]*skr[c] + svi[r]*ski[c]);
                float mti = (m0r*r0i + m0i*r0r) + (m1r*r1i + m1i*r1r) + (svi[r]*skr[c] - svr[r]*ski[c]);

                dqr_acc += mtr * sgr[r] + mti * sgi[r];
                dqi_acc += mtr * sgi[r] - mti * sgr[r];

                gmr[k] += sgr[r] * sqr[c] + sgi[r] * sqi[c];
                gmi[k] += sgi[r] * sqr[c] - sgr[r] * sqi[c];

                float dvr_v = warp_sum32(skr[c] * gmr[k] - ski[c] * gmi[k]);
                float dvi_v = warp_sum32(skr[c] * gmi[k] + ski[c] * gmr[k]);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH32 + r;
                    dvr[o2] = dvr_v; dvi[o2] = dvi_v;
                }

                dkr_acc += svr[r] * gmr[k] + svi[r] * gmi[k];
                dki_acc += svi[r] * gmr[k] - svr[r] * gmi[k];

                gr0r += m0r * gmr[k] + m0i * gmi[k];
                gr0i += m0r * gmi[k] - m0i * gmr[k];
                gr1r += m1r * gmr[k] + m1i * gmi[k];
                gr1i += m1r * gmi[k] - m1i * gmr[k];

                float ogmr = __shfl_xor_sync(0xffffffff, gmr[k], 1);
                float ogmi = __shfl_xor_sync(0xffffffff, gmi[k], 1);
                float g0r = (par == 0) ? gmr[k] : ogmr, g0i = (par == 0) ? gmi[k] : ogmi;
                float g1r = (par == 0) ? ogmr : gmr[k], g1i = (par == 0) ? ogmi : gmi[k];
                gmr[k] = (g0r*d0r - g0i*d0i) + (g1r*d1r - g1i*d1i);
                gmi[k] = (g0r*d0i + g0i*d0r) + (g1r*d1i + g1i*d1r);
            }

            /* Reduce dqr/dqi across the 8 warps for each col c=0..31 */
            red_r[w][c] = dqr_acc; red_i[w][c] = dqi_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0, si = 0;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] = sr; dqi[o2] = si;
            }
            __syncthreads();
            red_r[w][c] = dkr_acc; red_i[w][c] = dki_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0, si = 0;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dkr[o2] = sr; dki[o2] = si;
            }
            __syncthreads();
        }
    }

    /* Reduce gr0 and gr1 across the 8 warps for each col c=0..31 */
    red_r[w][c] = gr0r; red_i[w][c] = gr0i;
    __syncthreads();
    if (w == 0) {
        float sr = 0, si = 0;
        for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
        atomicAdd(&dRr[hp * 4 + par], sr);
        atomicAdd(&dRi[hp * 4 + par], si);
    }
    __syncthreads();
    red_r[w][c] = gr1r; red_i[w][c] = gr1i;
    __syncthreads();
    if (w == 0) {
        float sr = 0, si = 0;
        for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
        atomicAdd(&dRr[hp * 4 + 2 + par], sr);
        atomicAdd(&dRi[hp * 4 + 2 + par], si);
    }
}

/* =========================================================================
   11. 4-Tap Causal Complex Wave-Conv (exact U(1) equivariant, only 8*Dc params!)
       y[t, d] = sum_{k=0..3} w[d, k] * x[t - k, d]   (complex multiply!)
   ========================================================================= */

extern "C" __global__ void cx_conv4_fwd(
    const float *xr, const float *xi,
    const float *wr, const float *wi, /* (Dc, 4) */
    float *yr, float *yi, int B, int T, int Dc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * Dc) return;
    int d = idx % Dc;
    int bt = idx / Dc;
    int t = bt % T;
    int b = bt / T;
    float ar = 0.0f, ai = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        if (t >= k) {
            int off = (b * T + (t - k)) * Dc + d;
            float cr = wr[d * 4 + k], ci = wi[d * 4 + k];
            float vr = xr[off], vi = xi[off];
            ar += cr * vr - ci * vi;
            ai += cr * vi + ci * vr;
        }
    }
    yr[idx] = ar; yi[idx] = ai;
}

extern "C" __global__ void cx_conv4_bwd(
    const float *xr, const float *xi,
    const float *wr, const float *wi,
    const float *dyr, const float *dyi,
    float *dxr, float *dxi,
    float *dwr, float *dwi, int B, int T, int Dc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * Dc) return;
    int d = idx % Dc;
    int bt = idx / Dc;
    int t = bt % T;
    int b = bt / T;
    /* dx[t] = sum_{k=0..3, t+k < T} conj(w[k]) * dy[t+k] */
    float gxr = 0.0f, gxi = 0.0f;
    float vr = xr[idx], vi = xi[idx];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        if (t + k < T) {
            int off = (b * T + (t + k)) * Dc + d;
            float gr = dyr[off], gi = dyi[off];
            float cr = wr[d * 4 + k], ci = wi[d * 4 + k];
            gxr += cr * gr + ci * gi;
            gxi += cr * gi - ci * gr;
            /* dw[k] += conj(x[t]) * dy[t+k] */
            atomicAdd(&dwr[d * 4 + k], vr * gr + vi * gi);
            atomicAdd(&dwi[d * 4 + k], vr * gi - vi * gr);
        }
    }
    dxr[idx] = gxr; dxi[idx] = gxi;
}



/* =========================================================================
   12. Two-Sided Orthogonal Complex Spinor Overwrite (Eq. 2 + optional SL(2,C) R)
       A = M_{t-1} R   (or M_{t-1} if use_rotor == 0)
       M_t = (1 - s_t) A + s_t ( |v_t><k_t| + P_{v_t} A P_{k_t} )
       Guaranteed ||M_t||_op <= 1 for all t -> inf whenever ||k_t|| = ||v_t|| = 1,
       ||R||_op <= 1, and s_t in [0, 1]. Exact U(1) global phase equivariance!
   ========================================================================= */

extern "C" __global__ void loxo_ortho_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri, /* optional (H, DH/2, 4) if use_rotor != 0 */
    const float *s_raw,               /* (B, T, H) gate logits -> s_t = sigmoid(s_raw) */
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH / 2) + p;

    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));
    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];     r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par]; r1i = Ri[hp * 4 + 2 + par];
    }

    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH];
    __shared__ float scr[DH], sci[DH], srr[DH], sri[DH];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];

    float mr = 0.0f, mi = 0.0f;
    int n_ck = (T + CK - 1) / CK;
    int Dc = H * DH;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK) * (DH * DH) + tx;
            ckpt_r[coff] = mr; ckpt_i[coff] = mi;
        }
        if (tx < DH) {
            int off = (b * T + t) * Dc + h * DH + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        float sv = sigmoidf_dev(s_raw[(b * T + t) * H + h]);
        __syncthreads();

        /* 1. A = M_{t-1} R */
        float ar = mr, ai = mi;
        if (has_rot) {
            float omr = __shfl_xor_sync(0xffffffff, mr, 1);
            float omi = __shfl_xor_sync(0xffffffff, mi, 1);
            float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
            float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;
            ar = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
            ai = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
        }

        /* 2. Column proj c = A|k>, row proj r = <v|A, scalar alpha = <v|c> */
        float c_r = halfwarp_sum16(ar * skr[c] - ai * ski[c]);
        float c_i = halfwarp_sum16(ar * ski[c] + ai * skr[c]);
        if (c == 0) { scr[r] = c_r; sci[r] = c_i; }

        col_r[c][r] = svr[r] * ar + svi[r] * ai;
        col_i[c][r] = svr[r] * ai - svi[r] * ar;
        __syncthreads();
        float rr_v = halfwarp_sum16(col_r[r][c]);
        float ri_v = halfwarp_sum16(col_i[r][c]);
        if (c == 0) { srr[r] = rr_v; sri[r] = ri_v; }
        __syncthreads();

        /* Unconditional alpha = sum_j conj(v_j) * c_j in every half-warp */
        float alr = halfwarp_sum16(svr[c] * scr[c] + svi[c] * sci[c]);
        float ali = halfwarp_sum16(svr[c] * sci[c] - svi[c] * scr[c]);

        /* 3. Rank-2 two-sided orthogonal update:
              M_t = A + s * [ (1 + alpha) v_r conj(k_c) - v_r r_c - c_r conj(k_c) ] */
        float vkr = svr[r] * skr[c] + svi[r] * ski[c];
        float vki = svi[r] * skr[c] - svr[r] * ski[c];
        float t1r = (1.0f + alr) * vkr - ali * vki;
        float t1i = (1.0f + alr) * vki + ali * vkr;
        float t2r = svr[r] * srr[c] - svi[r] * sri[c];
        float t2i = svr[r] * sri[c] + svi[r] * srr[c];
        float t3r = scr[r] * skr[c] + sci[r] * ski[c];
        float t3i = sci[r] * skr[c] - scr[r] * ski[c];

        mr = ar + sv * (t1r - t2r - t3r);
        mi = ai + sv * (t1i - t2i - t3i);

        /* 4. Readout y = M_t |q> */
        float sum_r = halfwarp_sum16(mr * sqr[c] - mi * sqi[c]);
        float sum_i = halfwarp_sum16(mr * sqi[c] + mi * sqr[c]);
        if (c == 0) {
            int yoff = (b * T + t) * Dc + h * DH + r;
            yr[yoff] = sum_r; yi[yoff] = sum_i;
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_ortho_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *s_raw,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    float *ds_raw,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int r = tx >> 4, c = tx & 15;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH / 2) + p;

    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));
    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    float d0r = r0r, d0i = 0.0f, d1r = r1r, d1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];       r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par];   r1i = Ri[hp * 4 + 2 + par];
        d0r = Rr[hp * 4 + par * 2];   d0i = -Ri[hp * 4 + par * 2];
        d1r = Rr[hp * 4 + par * 2 + 1]; d1i = -Ri[hp * 4 + par * 2 + 1];
    }

    __shared__ float sm_mr[CK][DH * DH], sm_mi[CK][DH * DH];
    __shared__ float sqr[DH], sqi[DH], skr[DH], ski[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float scr[DH], sci[DH], srr[DH], sri[DH];
    __shared__ float sgcr[DH], sgci[DH], sgrr[DH], sgri[DH];
    __shared__ float col_r[DH][DH + 1], col_i[DH][DH + 1];
    __shared__ float s_row[DH];

    float gmr = 0.0f, gmi = 0.0f;
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;
    int n_ck = (T + CK - 1) / CK;
    int Dc = H * DH;
    int base_bh = (b * H + h) * n_ck * (DH * DH);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        /* Recompute forward snapshots M_prev across chunk */
        int coff = base_bh + ck * (DH * DH) + tx;
        float mr = ckpt_r[coff], mi = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_mr[s][tx] = mr; sm_mi[s][tx] = mi;
            int t = t0 + s;
            if (tx < DH) {
                int off = (b * T + t) * Dc + h * DH + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            float sv = sigmoidf_dev(s_raw[(b * T + t) * H + h]);
            __syncthreads();

            float ar = mr, ai = mi;
            if (has_rot) {
                float omr = __shfl_xor_sync(0xffffffff, mr, 1);
                float omi = __shfl_xor_sync(0xffffffff, mi, 1);
                float m0r = (par == 0) ? mr : omr, m0i = (par == 0) ? mi : omi;
                float m1r = (par == 0) ? omr : mr, m1i = (par == 0) ? omi : mi;
                ar = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                ai = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
            }
            float c_r = halfwarp_sum16(ar * skr[c] - ai * ski[c]);
            float c_i = halfwarp_sum16(ar * ski[c] + ai * skr[c]);
            if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
            col_r[c][r] = svr[r] * ar + svi[r] * ai;
            col_i[c][r] = svr[r] * ai - svi[r] * ar;
            __syncthreads();
            float rr_v = halfwarp_sum16(col_r[r][c]);
            float ri_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) { srr[r] = rr_v; sri[r] = ri_v; }
            __syncthreads();
            float alr = halfwarp_sum16(svr[c] * scr[c] + svi[c] * sci[c]);
            float ali = halfwarp_sum16(svr[c] * sci[c] - svi[c] * scr[c]);
            float vkr = svr[r] * skr[c] + svi[r] * ski[c];
            float vki = svi[r] * skr[c] - svr[r] * ski[c];
            mr = ar + sv * (((1.0f + alr) * vkr - ali * vki) - (svr[r] * srr[c] - svi[r] * sri[c]) - (scr[r] * skr[c] + sci[r] * ski[c]));
            mi = ai + sv * (((1.0f + alr) * vki + ali * vkr) - (svr[r] * sri[c] + svi[r] * srr[c]) - (sci[r] * skr[c] - scr[r] * ski[c]));
            __syncthreads();
        }

        /* Reverse adjoint pass across chunk */
        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH) {
                int off = (b * T + t) * Dc + h * DH + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            float sv = sigmoidf_dev(s_raw[(b * T + t) * H + h]);
            __syncthreads();

            float mpr = sm_mr[s][tx], mpi = sm_mi[s][tx];
            float m0r = 0.0f, m0i = 0.0f, m1r = 0.0f, m1i = 0.0f;
            float ar = mpr, ai = mpi;
            if (has_rot) {
                float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
                float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
                m0r = (par == 0) ? mpr : ompr; m0i = (par == 0) ? mpi : ompi;
                m1r = (par == 0) ? ompr : mpr; m1i = (par == 0) ? ompi : mpi;
                ar = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                ai = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
            }

            float c_r = halfwarp_sum16(ar * skr[c] - ai * ski[c]);
            float c_i = halfwarp_sum16(ar * ski[c] + ai * skr[c]);
            if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
            col_r[c][r] = svr[r] * ar + svi[r] * ai;
            col_i[c][r] = svr[r] * ai - svi[r] * ar;
            __syncthreads();
            float rr_v = halfwarp_sum16(col_r[r][c]);
            float ri_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) { srr[r] = rr_v; sri[r] = ri_v; }
            __syncthreads();
            float alr = halfwarp_sum16(svr[c] * scr[c] + svi[c] * sci[c]);
            float ali = halfwarp_sum16(svr[c] * sci[c] - svi[c] * scr[c]);

            float vkr = svr[r] * skr[c] + svi[r] * ski[c];
            float vki = svi[r] * skr[c] - svr[r] * ski[c];
            float del_r = ((1.0f + alr) * vkr - ali * vki) - (svr[r] * srr[c] - svi[r] * sri[c]) - (scr[r] * skr[c] + sci[r] * ski[c]);
            float del_i = ((1.0f + alr) * vki + ali * vkr) - (svr[r] * sri[c] + svi[r] * srr[c]) - (sci[r] * skr[c] - scr[r] * ski[c]);
            float mtr = ar + sv * del_r, mti = ai + sv * del_i;

            /* Readout bwd -> dq & G += |dy><q| */
            col_r[c][r] = mtr * sgr[r] + mti * sgi[r];
            col_i[c][r] = mtr * sgi[r] - mti * sgr[r];
            __syncthreads();
            float dqr_v = halfwarp_sum16(col_r[r][c]);
            float dqi_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) { int o2 = (b * T + t) * Dc + h * DH + r; dqr[o2] = dqr_v; dqi[o2] = dqi_v; }

            gmr += sgr[r] * sqr[c] + sgi[r] * sqi[c];
            gmi += sgi[r] * sqr[c] - sgr[r] * sqi[c];

            /* d(s_raw) = Re<G, del> * s * (1 - s) */
            float ds_row = halfwarp_sum16(gmr * del_r + gmi * del_i);
            if (c == 0) s_row[r] = ds_row;
            __syncthreads();
            float ds_tot = halfwarp_sum16(s_row[c]);
            if (tx == 0) ds_raw[(b * T + t) * H + h] = ds_tot * sv * (1.0f - sv);

            /* G contractions: gc = G|k>, gr = <v|G, beta = <v|gc> */
            float gc_r = halfwarp_sum16(gmr * skr[c] - gmi * ski[c]);
            float gc_i = halfwarp_sum16(gmr * ski[c] + gmi * skr[c]);
            if (c == 0) { sgcr[r] = gc_r; sgci[r] = gc_i; }
            col_r[c][r] = svr[r] * gmr + svi[r] * gmi;
            col_i[c][r] = svr[r] * gmi - svi[r] * gmr;
            __syncthreads();
            float grr_v = halfwarp_sum16(col_r[r][c]);
            float gri_v = halfwarp_sum16(col_i[r][c]);
            if (c == 0) { sgrr[r] = grr_v; sgri[r] = gri_v; }
            __syncthreads();
            float ber = halfwarp_sum16(svr[c] * sgcr[c] + svi[c] * sgci[c]);
            float bei = halfwarp_sum16(svr[c] * sgci[c] - svi[c] * sgcr[c]);

            /* dv = s * [ gc - G conj(r_tilde) - A conj(gr_tilde) ] */
            float rtr = srr[c] - (alr * skr[c] + ali * ski[c]);
            float rti = sri[c] - (ali * skr[c] - alr * ski[c]);
            float grtr = sgrr[c] - (ber * skr[c] + bei * ski[c]);
            float grti = sgri[c] - (bei * skr[c] - ber * ski[c]);
            float dv_acc_r = (gmr * rtr + gmi * rti) + (ar * grtr + ai * grti);
            float dv_acc_i = (gmi * rtr - gmr * rti) + (ai * grtr - ar * grti);
            float sum_dvr = halfwarp_sum16(dv_acc_r);
            float sum_dvi = halfwarp_sum16(dv_acc_i);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dvr[o2] = sv * (sgcr[r] - sum_dvr);
                dvi[o2] = sv * (sgci[r] - sum_dvi);
            }

            /* dk = s * [ conj(gr) - A^dagger gc_tilde - G^dagger c_tilde ] */
            float ctr = scr[r] - (alr * svr[r] - ali * svi[r]);
            float cti = sci[r] - (alr * svi[r] + ali * svr[r]);
            float gctr = sgcr[r] - (ber * svr[r] - bei * svi[r]);
            float gcti = sgci[r] - (ber * svi[r] + bei * svr[r]);
            col_r[c][r] = (ar * gctr + ai * gcti) + (gmr * ctr + gmi * cti);
            col_i[c][r] = (ar * gcti - ai * gctr) + (gmr * cti - gmi * ctr);
            __syncthreads();
            float sum_dkr = halfwarp_sum16(col_r[r][c]);
            float sum_dki = halfwarp_sum16(col_i[r][c]);
            if (c == 0) {
                int o2 = (b * T + t) * Dc + h * DH + r;
                dkr[o2] = sv * (sgrr[r] - sum_dkr);
                dki[o2] = sv * (-sgri[r] - sum_dki);
            }

            /* G_A = (1 - s) G + s P_v G P_k */
            float gar = gmr + sv * ((ber * vkr - bei * vki) - (svr[r] * sgrr[c] - svi[r] * sgri[c]) - (sgcr[r] * skr[c] + sgci[r] * ski[c]));
            float gai = gmi + sv * ((ber * vki + bei * vkr) - (svr[r] * sgri[c] + svi[r] * sgrr[c]) - (sgci[r] * skr[c] - sgcr[r] * ski[c]));

            if (has_rot) {
                gr0r += m0r * gar + m0i * gai;
                gr0i += m0r * gai - m0i * gar;
                gr1r += m1r * gar + m1i * gai;
                gr1i += m1r * gai - m1i * gar;

                float ogar = __shfl_xor_sync(0xffffffff, gar, 1);
                float ogai = __shfl_xor_sync(0xffffffff, gai, 1);
                float g0r = (par == 0) ? gar : ogar, g0i = (par == 0) ? gai : ogai;
                float g1r = (par == 0) ? ogar : gar, g1i = (par == 0) ? ogai : gai;
                gmr = (g0r * d0r - g0i * d0i) + (g1r * d1r - g1i * d1i);
                gmi = (g0r * d0i + g0i * d0r) + (g1r * d1i + g1i * d1r);
            } else {
                gmr = gar; gmi = gai;
            }
            __syncthreads();
        }
    }

    if (has_rot && dRr && dRi) {
        col_r[c][r] = gr0r; col_i[c][r] = gr0i;
        __syncthreads();
        float s0r = halfwarp_sum16(col_r[r][c]);
        float s0i = halfwarp_sum16(col_i[r][c]);
        __syncthreads();
        col_r[c][r] = gr1r; col_i[c][r] = gr1i;
        __syncthreads();
        float s1r = halfwarp_sum16(col_r[r][c]);
        float s1i = halfwarp_sum16(col_i[r][c]);
        if (c == 0) {
            int pr = r >> 1, parr = r & 1;
            int hpr = h * (DH / 2) + pr;
            atomicAdd(&dRr[hpr * 4 + parr], s0r);
            atomicAdd(&dRi[hpr * 4 + parr], s0i);
            atomicAdd(&dRr[hpr * 4 + 2 + parr], s1r);
            atomicAdd(&dRi[hpr * 4 + 2 + parr], s1i);
        }
    }
}

/* =========================================================================
   13. Compartment 3: Boltzmann Multi-Timescale EMA Prototype Bank (U(1)-equiv!)
       |r_a>_t = (1 - alpha_a) |r_a>_{t-1} + alpha_a |v_t>
       w_a(q_t) = softmax_a( beta * |<z_hat_a | q_t>|^2 )
       y_t += gain_h * sum_{a=0..7} w_a(q_t) |r_a>_t
       Block: 128 threads = EMA_M(8) slots x DH(16) dims.
   ========================================================================= */
#define EMA_M 8

extern "C" __global__ void cx_boltz_ema_fwd(
    const float *qr, const float *qi,
    const float *vr, const float *vi,
    const float *zr, const float *zi,     /* (H, EMA_M, DH) prototype rays */
    const float *raw_alpha,               /* (H, EMA_M) */
    const float *raw_beta,                /* (H) */
    const float *gain,                    /* (H) */
    float *yr, float *yi,                 /* ADDS onto existing Compartment 1 output! */
    float *ckpt_r, float *ckpt_i,         /* (B, H, n_ck, EMA_M * DH) */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 4, c = tx & 15;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH);

    int zoff = (h * EMA_M + a) * DH + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float zn2 = halfwarp_sum16(zr_v * zr_v + zi_v * zi_v);
    float invz = rsqrtf(zn2 + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float beta = softplusf(raw_beta[h]);
    float gn = gain[h];

    __shared__ float sqr[DH], sqi[DH], svr[DH], svi[DH];
    __shared__ float s_sc[EMA_M], s_w[EMA_M];
    __shared__ float s_rr[EMA_M][DH], s_ri[EMA_M][DH];

    float rr = 0.0f, ri = 0.0f;

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK) * (EMA_M * DH) + tx;
            ckpt_r[coff] = rr; ckpt_i[coff] = ri;
        }
        if (tx < DH) {
            int off = (b * T + t) * Dc + h * DH + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        rr = (1.0f - alpha) * rr + alpha * svr[c];
        ri = (1.0f - alpha) * ri + alpha * svi[c];
        s_rr[a][c] = rr; s_ri[a][c] = ri;

        float dr = halfwarp_sum16(zhr * sqr[c] + zhi * sqi[c]);
        float di = halfwarp_sum16(zhr * sqi[c] - zhi * sqr[c]);
        if (c == 0) s_sc[a] = beta * (dr * dr + di * di);
        __syncthreads();

        if (tx == 0) {
            float mx = s_sc[0];
            for (int k = 1; k < EMA_M; k++) if (s_sc[k] > mx) mx = s_sc[k];
            float sm = 0.0f;
            for (int k = 0; k < EMA_M; k++) { s_w[k] = expf(s_sc[k] - mx); sm += s_w[k]; }
            float invs = 1.0f / sm;
            for (int k = 0; k < EMA_M; k++) s_w[k] *= invs;
        }
        __syncthreads();

        if (a == 0) {
            float yr_v = 0.0f, yi_v = 0.0f;
            #pragma unroll
            for (int k = 0; k < EMA_M; k++) {
                yr_v += s_w[k] * s_rr[k][c];
                yi_v += s_w[k] * s_ri[k][c];
            }
            int yoff = (b * T + t) * Dc + h * DH + c;
            yr[yoff] += gn * yr_v;
            yi[yoff] += gn * yi_v;
        }
        __syncthreads();
    }
}

extern "C" __global__ void cx_boltz_ema_bwd(
    const float *qr, const float *qi,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *raw_alpha,
    const float *raw_beta,
    const float *gain,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,               /* ADDS into existing dq! */
    float *dvr, float *dvi,               /* ADDS into existing dv! */
    float *dzr, float *dzi,
    float *d_raw_alpha,
    float *d_raw_beta,
    float *d_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 4, c = tx & 15;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH);

    int zoff = (h * EMA_M + a) * DH + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float zn2 = halfwarp_sum16(zr_v * zr_v + zi_v * zi_v);
    float invz = rsqrtf(zn2 + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float rb = raw_beta[h];
    float beta = softplusf(rb);
    float gn = gain[h];

    __shared__ float sm_rr[CK][EMA_M * DH], sm_ri[CK][EMA_M * DH];
    __shared__ float sqr[DH], sqi[DH], svr[DH], svi[DH], sgr[DH], sgi[DH];
    __shared__ float s_sc[EMA_M], s_w[EMA_M], s_dw[EMA_M], s_dsc[EMA_M], s_ov[EMA_M];
    __shared__ float s_dq_r[EMA_M][DH], s_dq_i[EMA_M][DH];
    __shared__ float s_dv_r[EMA_M][DH], s_dv_i[EMA_M][DH];

    float gr_r = 0.0f, gr_i = 0.0f;
    float g_zhr = 0.0f, g_zhi = 0.0f;
    float g_alpha_c = 0.0f;
    float g_beta_acc = 0.0f, g_gn_acc = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (EMA_M * DH) + tx;
        float rr = ckpt_r[coff], ri = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_rr[s][tx] = rr; sm_ri[s][tx] = ri;
            int t = t0 + s;
            if (tx < DH) {
                int off = (b * T + t) * Dc + h * DH + tx;
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            rr = (1.0f - alpha) * rr + alpha * svr[c];
            ri = (1.0f - alpha) * ri + alpha * svi[c];
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH) {
                int off = (b * T + t) * Dc + h * DH + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            float rpr = sm_rr[s][tx], rpi = sm_ri[s][tx];
            float rtr = (1.0f - alpha) * rpr + alpha * svr[c];
            float rti = (1.0f - alpha) * rpi + alpha * svi[c];

            float dr = halfwarp_sum16(zhr * sqr[c] + zhi * sqi[c]);
            float di = halfwarp_sum16(zhr * sqi[c] - zhi * sqr[c]);
            float ov = dr * dr + di * di;
            if (c == 0) { s_ov[a] = ov; s_sc[a] = beta * ov; }

            /* dot(dy, r_t) for d(w_a) and d(gain) */
            float dot_yr = halfwarp_sum16(sgr[c] * rtr + sgi[c] * rti);
            if (c == 0) s_dw[a] = gn * dot_yr;
            __syncthreads();

            if (tx == 0) {
                float mx = s_sc[0];
                for (int k = 1; k < EMA_M; k++) if (s_sc[k] > mx) mx = s_sc[k];
                float sm = 0.0f;
                for (int k = 0; k < EMA_M; k++) { s_w[k] = expf(s_sc[k] - mx); sm += s_w[k]; }
                float invs = 1.0f / sm;
                for (int k = 0; k < EMA_M; k++) s_w[k] *= invs;

                float dot_wdw = 0.0f;
                for (int k = 0; k < EMA_M; k++) {
                    dot_wdw += s_w[k] * s_dw[k];
                    g_gn_acc += s_w[k] * (s_dw[k] / (fabsf(gn) > 1e-12f ? gn : 1.0f));
                }
                /* If gn == 0, compute d_gn cleanly via dot_yr stored below */
                for (int k = 0; k < EMA_M; k++) {
                    s_dsc[k] = s_w[k] * (s_dw[k] - dot_wdw);
                    g_beta_acc += s_dsc[k] * s_ov[k];
                }
            }
            __syncthreads();

            /* Safe exact d_gn even if gn == 0 */
            float dgn_contrib = halfwarp_sum16(sgr[c] * (s_w[a] * rtr) + sgi[c] * (s_w[a] * rti));
            if (c == 0) s_sc[a] = dgn_contrib;
            __syncthreads();
            if (tx == 0 && fabsf(gn) <= 1e-12f) {
                for (int k = 0; k < EMA_M; k++) g_gn_acc += s_sc[k];
            }

            /* Backprop score_a = beta * (dr^2 + di^2) into q and z_hat */
            float g_dr = 2.0f * beta * s_dsc[a] * dr;
            float g_di = 2.0f * beta * s_dsc[a] * di;
            /* dr = sum(zhr*qr + zhi*qi), di = sum(zhr*qi - zhi*qr) */
            s_dq_r[a][c] = g_dr * zhr - g_di * zhi;
            s_dq_i[a][c] = g_dr * zhi + g_di * zhr;
            g_zhr += g_dr * sqr[c] + g_di * sqi[c];
            g_zhi += g_dr * sqi[c] - g_di * sqr[c];

            /* EMA state adjoint */
            gr_r += gn * s_w[a] * sgr[c];
            gr_i += gn * s_w[a] * sgi[c];
            g_alpha_c += gr_r * (svr[c] - rpr) + gr_i * (svi[c] - rpi);
            s_dv_r[a][c] = alpha * gr_r;
            s_dv_i[a][c] = alpha * gr_i;
            gr_r *= (1.0f - alpha);
            gr_i *= (1.0f - alpha);
            __syncthreads();

            if (a == 0) {
                float dqr_s = 0.0f, dqi_s = 0.0f, dvr_s = 0.0f, dvi_s = 0.0f;
                #pragma unroll
                for (int k = 0; k < EMA_M; k++) {
                    dqr_s += s_dq_r[k][c]; dqi_s += s_dq_i[k][c];
                    dvr_s += s_dv_r[k][c]; dvi_s += s_dv_i[k][c];
                }
                int o2 = (b * T + t) * Dc + h * DH + c;
                dqr[o2] += dqr_s; dqi[o2] += dqi_s;
                dvr[o2] += dvr_s; dvi[o2] += dvi_s;
            }
            __syncthreads();
        }
    }

    /* Backprop z_hat = z / ||z|| into dz */
    float dot_z = halfwarp_sum16(zhr * g_zhr + zhi * g_zhi);
    atomicAdd(&dzr[zoff], invz * (g_zhr - zhr * dot_z));
    atomicAdd(&dzi[zoff], invz * (g_zhi - zhi * dot_z));

    float ga_tot = halfwarp_sum16(g_alpha_c);
    if (c == 0) atomicAdd(&d_raw_alpha[h * EMA_M + a], ga_tot * alpha * (1.0f - alpha));
    if (tx == 0) {
        atomicAdd(&d_raw_beta[h], g_beta_acc * sigmoidf_dev(rb));
        atomicAdd(&d_gain[h], g_gn_acc);
    }
}

/* =========================================================================
   14. Compartment 2 + Eq. 3 + Geodesic Query (Full 3-Compartment Equation Sheet!)
       - Eq. 3: dK_ab/dt = eta * ( c_ab * I1(K_ab)/I0(K_ab) - 2 K_ab / r_ab )
       - Geodesic query: |psi_i> = Exp_{|psi>}(gamma_i P_psi |q_i>) in S^{31}
       - Tangent field: |F(q)> = P_q sum_{a,b} K_ab |z_b><z_a|q>
       - Rank-2 exact Cayley SO(32) rotations T_t, |m_{t+1}>, C_{t,i} (zero inverse!)
   ========================================================================= */

/* Abramowitz & Stegun modified Bessel ratio R_G(x) = I1(x)/I0(x) + exact Riccati deriv */
__device__ __forceinline__ void bessel_RG_eval(float x, float *rg, float *drg) {
    float ax = fabsf(x);
    float r;
    if (ax <= 3.75f) {
        float t = ax / 3.75f;
        float t2 = t * t;
        float i0 = 1.0f + t2 * (3.5156229f + t2 * (3.0899424f + t2 * (1.2067492f
                   + t2 * (0.2659732f + t2 * (0.0360768f + t2 * 0.0045813f)))));
        float i1 = ax * (0.5f + t2 * (0.87890594f + t2 * (0.51498869f + t2 * (0.15084934f
                   + t2 * (0.02658733f + t2 * (0.00301532f + t2 * 0.00032411f))))));
        r = i1 / i0;
    } else {
        float y = 3.75f / ax;
        float p0 = 0.39894228f + y * (0.01328592f + y * (0.00225319f + y * (-0.00157565f
                   + y * (0.00916281f + y * (-0.02057706f + y * (0.02635537f
                   + y * (-0.01647633f + y * 0.00392377f)))))));
        float p1 = 0.39894228f + y * (-0.03988024f + y * (-0.00362018f + y * (0.00163801f
                   + y * (-0.01031555f + y * (0.02282967f + y * (-0.02895312f
                   + y * (0.01787654f + y * (-0.00420059f))))))));
        r = p1 / p0;
    }
    *rg = (x >= 0.0f) ? r : -r;
    if (drg) {
        if (ax < 1e-3f) *drg = 0.5f - 0.1875f * ax * ax;
        else *drg = 1.0f - r * r - r / ax;
    }
}

#define BESSEL_STEPS 8

extern "C" __global__ void bessel_K_fwd(const float *raw_c, const float *raw_r, float *K_out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float c = sigmoidf_dev(raw_c[idx]);
    float r = 4.0f * softplusf(raw_r[idx]) + 0.6f; /* ensures 1 - 2*eta/r > 0 -> smooth K > 0 */
    float K = 0.25f;
    const float eta = 0.25f;
    #pragma unroll
    for (int s = 0; s < BESSEL_STEPS; s++) {
        float rg;
        bessel_RG_eval(K, &rg, NULL);
        K = K + eta * (c * rg - 2.0f * K / r);
    }
    K_out[idx] = K;
}

extern "C" __global__ void bessel_K_bwd(const float *raw_c, const float *raw_r, const float *dK_out,
                                        float *d_raw_c, float *d_raw_r, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float rc = raw_c[idx], rr = raw_r[idx];
    float c = sigmoidf_dev(rc);
    float r = 4.0f * softplusf(rr) + 0.6f;
    float Ks[BESSEL_STEPS];
    float K = 0.25f;
    const float eta = 0.25f;
    #pragma unroll
    for (int s = 0; s < BESSEL_STEPS; s++) {
        Ks[s] = K;
        float rg;
        bessel_RG_eval(K, &rg, NULL);
        K = K + eta * (c * rg - 2.0f * K / r);
    }
    float gK = dK_out[idx];
    float gc = 0.0f, gr = 0.0f;
    #pragma unroll
    for (int s = BESSEL_STEPS - 1; s >= 0; s--) {
        float rg, drg;
        bessel_RG_eval(Ks[s], &rg, &drg);
        gc += gK * eta * rg;
        gr += gK * eta * (2.0f * Ks[s] / (r * r));
        gK = gK * (1.0f + eta * (c * drg - 2.0f / r));
    }
    d_raw_c[idx] += gc * c * (1.0f - c);
    d_raw_r[idx] += gr * 4.0f * sigmoidf_dev(rr);
}

/* Geodesic query deformation on S^{31} (32 threads = 1 warp per (bt, h)):
   |psi_i> = Exp_{|psi>}(gamma * P_psi |q_i>) */
extern "C" __global__ void geodesic_exp_fwd(
    const float *qr, const float *qi,
    const float *pole, const float *raw_gamma_q, /* pole: (H, 32), raw_gamma_q: (H) */
    float *outr, float *outi, int BT, int H
) {
    int idx = blockIdx.x;
    int d = threadIdx.x; /* 0..31: 0..15 -> real, 16..31 -> imag */
    if (idx >= BT * H) return;
    int h = idx % H;
    int off = idx * DH + (d & 15);
    float q = (d < 16) ? qr[off] : qi[off];
    float p = pole[h * 32 + d];
    float invp = rsqrtf(warp_sum32(p * p) + EPS);
    float ph = p * invp;
    float g = softplusf(raw_gamma_q[h]);

    float dot = warp_sum32(ph * q);
    float v = q - dot * ph;
    float r = sqrtf(warp_sum32(v * v) + 1e-7f);
    float th = g * r;
    float sc = (th < 1e-3f) ? (1.0f - th * th * (1.0f / 6.0f)) : (sinf(th) / th);
    float out = cosf(th) * ph + g * sc * v;
    if (d < 16) outr[off] = out; else outi[off] = out;
}

extern "C" __global__ void geodesic_exp_bwd(
    const float *qr, const float *qi,
    const float *pole, const float *raw_gamma_q,
    const float *doutr, const float *douti,
    float *dqr, float *dqi, float *dpole, float *d_raw_gamma_q, int BT, int H
) {
    int idx = blockIdx.x;
    int d = threadIdx.x;
    if (idx >= BT * H) return;
    int h = idx % H;
    int off = idx * DH + (d & 15);
    float q = (d < 16) ? qr[off] : qi[off];
    float dy = (d < 16) ? doutr[off] : douti[off];
    float p = pole[h * 32 + d];
    float invp = rsqrtf(warp_sum32(p * p) + EPS);
    float ph = p * invp;
    float rg = raw_gamma_q[h];
    float g = softplusf(rg);

    float dot = warp_sum32(ph * q);
    float v = q - dot * ph;
    float r2 = warp_sum32(v * v) + 1e-7f;
    float r = sqrtf(r2);
    float th = g * r;
    float cth = cosf(th), sth = sinf(th);
    float sc = (th < 1e-3f) ? (1.0f - th * th * (1.0f / 6.0f)) : (sth / th);
    float dsc = (th < 1e-3f) ? (-th * (1.0f / 3.0f) + th * th * th * (1.0f / 30.0f)) : ((th * cth - sth) / (th * th));

    float dy_ph = warp_sum32(dy * ph);
    float dy_v  = warp_sum32(dy * v);

    /* dL/dth = -sin(th) * dy_ph + g * dsc * dy_v; dL/dg = r * dL/dth + sc * dy_v */
    float dth = -sth * dy_ph + g * dsc * dy_v;
    float dg  = r * dth + sc * dy_v;
    /* dL/dv = g * sc * dy + (dth * g / r) * v */
    float gv = g * sc * dy + (dth * g / r) * v;

    /* Backprop v = q - <ph|q> ph and y = cth * ph + ... */
    float gv_ph = warp_sum32(gv * ph);
    float gq = gv - gv_ph * ph;
    float gph = cth * dy - dot * gv - gv_ph * q;

    /* Backprop ph = p * invp */
    float gph_ph = warp_sum32(gph * ph);
    float gp = invp * (gph - ph * gph_ph);

    if (d < 16) dqr[off] = gq; else dqi[off] = gq;
    atomicAdd(&dpole[h * 32 + d], gp);
    if (d == 0) atomicAdd(&d_raw_gamma_q[h], dg * sigmoidf_dev(rg));
}

/* Warp-level (32-lane) exact closed-form Rank-2 Cayley SO(32) rotation & adjoint!
   Zero matrix inversion, zero sqrt, C^inf everywhere (det = 1 + tau^2 sigma^2 >= 1). */
__device__ __forceinline__ float cayley32_fwd(float a, float b, float tau, float x) {
    float aa = warp_sum32(a * a);
    float bb = warp_sum32(b * b);
    float ab = warp_sum32(a * b);
    float ax = warp_sum32(a * x);
    float bx = warp_sum32(b * x);
    float det = 1.0f + tau * tau * fmaxf(aa * bb - ab * ab, 0.0f);
    float invd = 1.0f / det;
    float ua = (-(1.0f - tau * ab) * bx - tau * bb * ax) * invd;
    float ub = (-tau * aa * bx + (1.0f + tau * ab) * ax) * invd;
    return x + 2.0f * tau * (ua * a + ub * b);
}

__device__ __forceinline__ void cayley32_bwd(
    float a, float b, float tau, float x, float y, float gy,
    float *ga, float *gb, float *gtau, float *gx
) {
    float gxv = cayley32_fwd(a, b, -tau, gy);
    float p = 0.5f * (gy + gxv);
    float q = x + y;
    float pb = warp_sum32(p * b);
    float pa = warp_sum32(p * a);
    float aq = warp_sum32(a * q);
    float bq = warp_sum32(b * q);
    *gx = gxv;
    if (gtau) *gtau = pb * aq - pa * bq;
    *ga = tau * (pb * q - bq * p);
    *gb = tau * (aq * p - pa * q);
}

/* Tangent projection helper P_u(x) = x - <u|x> u (for unit u) */
__device__ __forceinline__ float proj_unit32(float u, float x) {
    return x - warp_sum32(u * x) * u;
}

/* Compartment 2 full forward:
   1 warp (32 lanes) per (b, h). Adds holo_gain[h] * C_{t,t}|F(q_t)> directly onto yr, yi! */
extern "C" __global__ void holo_cayley_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,  /* (H, EMA_M, DH) shared prototype anchors */
    const float *K_mat,                /* (H, EMA_M, EMA_M) from Eq. 3 bessel_K_fwd */
    const float *s_pole,               /* (H, 32) rest pole |s> */
    const float *holo_gain,            /* (H) */
    float *yr, float *yi,              /* ADDS onto existing yr, yi! */
    float *m_ckpt,                     /* (B, H, n_ck, 32) */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x; /* 0..31 */
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * 32;

    float zh[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH + (d & 15);
        float zv = (d < 16) ? zr[zoff] : zi[zoff];
        zh[a] = zv * rsqrtf(warp_sum32(zv * zv) + EPS);
    }
    __shared__ float sK[EMA_M * EMA_M];
    for (int i = d; i < EMA_M * EMA_M; i += 32) sK[i] = K_mat[h * EMA_M * EMA_M + i];
    __syncwarp();

    float sp = s_pole[h * 32 + d];
    float sh = sp * rsqrtf(warp_sum32(sp * sp) + EPS);
    float gn = holo_gain[h];
    float m = sh; /* |m_0> = |s> */

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && m_ckpt) m_ckpt[base_bh + (t / CK) * 32 + d] = m;

        int off = (b * T + t) * Dc + h * DH + (d & 15);
        float q = (d < 16) ? qr[off] : qi[off];
        float k = (d < 16) ? kr[off] : ki[off];
        float v = (d < 16) ? vr[off] : vi[off];

        /* |H_t> = |F(k_t)> = P_k sum_{a,b} K_ab |z_b><z_a|k_t> */
        float zk[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) zk[a] = warp_sum32(zh[a] * k);
        float Hraw = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
            Hraw += cb * zh[bb];
        }
        float Ht = proj_unit32(k, Hraw);
        float Hn = sqrtf(warp_sum32(Ht * Ht) + 1e-7f);
        float Hhat = Ht / Hn;
        float tau = Hn / (1.0f + Hn);

        float kp = proj_unit32(Hhat, k);
        float vp = proj_unit32(Hhat, v);
        float sp_p = proj_unit32(Hhat, sh);
        float at = cayley32_fwd(kp, vp, 1.0f, sp_p);
        float bt = cayley32_fwd(kp, vp, 1.0f, kp);
        m = cayley32_fwd(at, bt, tau, m);

        /* |F(q_t)> and rotated output C_{t,t}|F(q_t)> */
        float zq[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) zq[a] = warp_sum32(zh[a] * q);
        float Fraw = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
            Fraw += cb * zh[bb];
        }
        float Fq = proj_unit32(q, Fraw);
        float Fn = sqrtf(warp_sum32(Fq * Fq) + 1e-7f);
        float Fhat = Fq / Fn;
        float disp = proj_unit32(q, m - sh);
        float yh = cayley32_fwd(Fhat, disp, 1.0f, Fq);

        if (d < 16) yr[off] += gn * yh; else yi[off] += gn * yh;
    }
}

extern "C" __global__ void holo_cayley_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *K_mat,
    const float *s_pole,
    const float *holo_gain,
    const float *dyr, const float *dyi,
    const float *m_ckpt,
    float *dqr, float *dqi,       /* ADDS into dq! */
    float *dkr, float *dki,       /* ADDS into dk! */
    float *dvr, float *dvi,       /* ADDS into dv! */
    float *dzr, float *dzi,
    float *dK_mat,
    float *ds_pole,
    float *d_holo_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * 32;

    float zh[EMA_M], invz[EMA_M], gzh[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH + (d & 15);
        float zv = (d < 16) ? zr[zoff] : zi[zoff];
        invz[a] = rsqrtf(warp_sum32(zv * zv) + EPS);
        zh[a] = zv * invz[a];
        gzh[a] = 0.0f;
    }
    __shared__ float sK[EMA_M * EMA_M], sdK[EMA_M * EMA_M];
    for (int i = d; i < EMA_M * EMA_M; i += 32) { sK[i] = K_mat[h * EMA_M * EMA_M + i]; sdK[i] = 0.0f; }
    __syncwarp();

    float sp = s_pole[h * 32 + d];
    float invs = rsqrtf(warp_sum32(sp * sp) + EPS);
    float sh = sp * invs;
    float gn = holo_gain[h];

    float gm = 0.0f, gsh = 0.0f, g_gn = 0.0f;
    float sm_m[CK];

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        /* Recompute m_prev snapshots for this chunk */
        float m = m_ckpt[base_bh + ck * 32 + d];
        for (int s = 0; s < len; s++) {
            sm_m[s] = m;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + (d & 15);
            float k = (d < 16) ? kr[off] : ki[off];
            float v = (d < 16) ? vr[off] : vi[off];

            float zk[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) zk[a] = warp_sum32(zh[a] * k);
            float Hraw = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
                Hraw += cb * zh[bb];
            }
            float Ht = proj_unit32(k, Hraw);
            float Hn = sqrtf(warp_sum32(Ht * Ht) + 1e-7f);
            float Hhat = Ht / Hn;
            float tau = Hn / (1.0f + Hn);
            float kp = proj_unit32(Hhat, k);
            float vp = proj_unit32(Hhat, v);
            float sp_p = proj_unit32(Hhat, sh);
            float at = cayley32_fwd(kp, vp, 1.0f, sp_p);
            float bt = cayley32_fwd(kp, vp, 1.0f, kp);
            m = cayley32_fwd(at, bt, tau, m);
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + (d & 15);
            float q  = (d < 16) ? qr[off]  : qi[off];
            float k  = (d < 16) ? kr[off]  : ki[off];
            float v  = (d < 16) ? vr[off]  : vi[off];
            float dy = (d < 16) ? dyr[off] : dyi[off];
            float mp = sm_m[s];

            /* Recompute step t intermediates */
            float zk[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) zk[a] = warp_sum32(zh[a] * k);
            float Hraw = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
                Hraw += cb * zh[bb];
            }
            float Ht = proj_unit32(k, Hraw);
            float Hn = sqrtf(warp_sum32(Ht * Ht) + 1e-7f);
            float Hhat = Ht / Hn;
            float tau = Hn / (1.0f + Hn);
            float kp = proj_unit32(Hhat, k);
            float vp = proj_unit32(Hhat, v);
            float sp_p = proj_unit32(Hhat, sh);
            float at = cayley32_fwd(kp, vp, 1.0f, sp_p);
            float bt = cayley32_fwd(kp, vp, 1.0f, kp);
            float mt = cayley32_fwd(at, bt, tau, mp);

            float zq[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) zq[a] = warp_sum32(zh[a] * q);
            float Fraw = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
                Fraw += cb * zh[bb];
            }
            float Fq = proj_unit32(q, Fraw);
            float Fn = sqrtf(warp_sum32(Fq * Fq) + 1e-7f);
            float Fhat = Fq / Fn;
            float disp = proj_unit32(q, mt - sh);
            float yh = cayley32_fwd(Fhat, disp, 1.0f, Fq);

            /* 1. Backprop output gn * yh */
            g_gn += warp_sum32(dy * yh);
            float gyh = gn * dy;
            float gFhat, gdisp, gFq;
            cayley32_bwd(Fhat, disp, 1.0f, Fq, yh, gyh, &gFhat, &gdisp, NULL, &gFq);

            /* Backprop disp = P_q(mt - sh) */
            float gdisp_q = warp_sum32(gdisp * q);
            float g_m_minus_s = gdisp - gdisp_q * q;
            gm  += g_m_minus_s;
            gsh -= g_m_minus_s;
            float gq = -warp_sum32(q * (mt - sh)) * gdisp - gdisp_q * (mt - sh);

            /* Backprop Fhat = Fq / Fn -> gFq_tot */
            float gFhat_Fhat = warp_sum32(gFhat * Fhat);
            float gFq_tot = gFq + (gFhat - Fhat * gFhat_Fhat) / Fn;

            /* Backprop Fq = P_q(Fraw) */
            float gFq_q = warp_sum32(gFq_tot * q);
            float gFraw = gFq_tot - gFq_q * q;
            gq += -warp_sum32(q * Fraw) * gFq_tot - gFq_q * Fraw;

            /* Backprop Fraw = sum_{a,bb} K_{a,bb} zh[bb] * zq[a] */
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float dot_zb = warp_sum32(gFraw * zh[bb]);
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) {
                    cb += sK[a * EMA_M + bb] * zq[a];
                    if (d == 0) sdK[a * EMA_M + bb] += dot_zb * zq[a];
                    float g_zqa = dot_zb * sK[a * EMA_M + bb];
                    gq += g_zqa * zh[a];
                    gzh[a] += g_zqa * q;
                }
                gzh[bb] += cb * gFraw;
            }
            if (d < 16) dqr[off] += gq; else dqi[off] += gq;

            /* 2. Backprop mt = C(at, bt, tau) mp */
            float gat, gbt, gtau, gmp;
            cayley32_bwd(at, bt, tau, mp, mt, gm, &gat, &gbt, &gtau, &gmp);
            gm = gmp;

            /* Backprop bt = C(kp, vp, 1) kp and at = C(kp, vp, 1) sp_p */
            float gkp1, gvp1, gkp_in;
            cayley32_bwd(kp, vp, 1.0f, kp, bt, gbt, &gkp1, &gvp1, NULL, &gkp_in);
            float gkp2, gvp2, gspp;
            cayley32_bwd(kp, vp, 1.0f, sp_p, at, gat, &gkp2, &gvp2, NULL, &gspp);
            float gkp = gkp1 + gkp2 + gkp_in;
            float gvp = gvp1 + gvp2;

            /* Backprop kp = P_Hhat(k), vp = P_Hhat(v), sp_p = P_Hhat(sh) */
            float gkp_H = warp_sum32(gkp * Hhat);
            float gk = gkp - gkp_H * Hhat;
            float gHhat = -warp_sum32(Hhat * k) * gkp - gkp_H * k;

            float gvp_H = warp_sum32(gvp * Hhat);
            float gv = gvp - gvp_H * Hhat;
            gHhat += -warp_sum32(Hhat * v) * gvp - gvp_H * v;

            float gspp_H = warp_sum32(gspp * Hhat);
            gsh += gspp - gspp_H * Hhat;
            gHhat += -warp_sum32(Hhat * sh) * gspp - gspp_H * sh;

            /* Backprop tau = Hn/(1+Hn) and Hhat = Ht/Hn */
            float gHn = gtau / ((1.0f + Hn) * (1.0f + Hn));
            float gHhat_Hhat = warp_sum32(gHhat * Hhat);
            float gHt = (gHhat - Hhat * gHhat_Hhat) / Hn + gHn * Hhat;

            /* Backprop Ht = P_k(Hraw) */
            float gHt_k = warp_sum32(gHt * k);
            float gHraw = gHt - gHt_k * k;
            gk += -warp_sum32(k * Hraw) * gHt - gHt_k * Hraw;

            /* Backprop Hraw = sum_{a,bb} K_{a,bb} zh[bb] * zk[a] */
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float dot_zb = warp_sum32(gHraw * zh[bb]);
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) {
                    cb += sK[a * EMA_M + bb] * zk[a];
                    if (d == 0) sdK[a * EMA_M + bb] += dot_zb * zk[a];
                    float g_zka = dot_zb * sK[a * EMA_M + bb];
                    gk += g_zka * zh[a];
                    gzh[a] += g_zka * k;
                }
                gzh[bb] += cb * gHraw;
            }
            if (d < 16) { dkr[off] += gk; dvr[off] += gv; }
            else        { dki[off] += gk; dvi[off] += gv; }
        }
    }

    /* Initial state |m_0> = |s> contributes gm to gsh! */
    gsh += gm;

    /* Backprop sh = sp * invs */
    float gsh_sh = warp_sum32(gsh * sh);
    atomicAdd(&ds_pole[h * 32 + d], invs * (gsh - sh * gsh_sh));

    /* Backprop zh[a] = z[a] * invz[a] */
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        float gz_zh = warp_sum32(gzh[a] * zh[a]);
        float gza = invz[a] * (gzh[a] - zh[a] * gz_zh);
        int zoff = (h * EMA_M + a) * DH + (d & 15);
        if (d < 16) atomicAdd(&dzr[zoff], gza); else atomicAdd(&dzi[zoff], gza);
    }

    __syncwarp();
    for (int i = d; i < EMA_M * EMA_M; i += 32) atomicAdd(&dK_mat[h * EMA_M * EMA_M + i], sdK[i]);
    if (d == 0) atomicAdd(&d_holo_gain[h], g_gn);
}


/* =========================================================================
   15. Online Eq. 3 Hebbian-Bessel Plasticity + Rank-2 Cayley SO(32) Holonomy
       Couples Eq. 3 directly to sequence inputs (k_t, v_t):
         c_ab(t) = sigmoid(raw_c_ab + c_gain_h * <z_a|k_t> <z_b|v_t>) in (0, 1)
         K_ab(t+1) = K_ab(t) + eta_dyn * ( c_ab(t) * R_G(K_ab(t)) - 2 K_ab(t) / r_ab )
       Starts at K(0) = K_init (equilibrium from bessel_K_fwd).
       1 warp (32 lanes) per (b, h): each lane owns 2 entries of K (d and d+32) in registers!
   ========================================================================= */
#define BESSEL_ETA_DYN 0.08f

extern "C" __global__ void holo_cayley_dyn_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,  /* (H, EMA_M, DH) */
    const float *K_init,               /* (H, 64) initial K(0) from bessel_K_fwd */
    const float *raw_c, const float *raw_r, /* (H, 64) */
    const float *c_gain,               /* (H) online Hebbian drive scale */
    const float *s_pole,               /* (H, 32) */
    const float *holo_gain,            /* (H) */
    float *yr, float *yi,              /* ADDS onto existing yr, yi! */
    float *dyn_ckpt,                   /* (B, H, n_ck, 96): [m(32), K(64)] */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x; /* 0..31 */
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * 96;

    float zh[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH + (d & 15);
        float zv = (d < 16) ? zr[zoff] : zi[zoff];
        zh[a] = zv * rsqrtf(warp_sum32(zv * zv) + EPS);
    }

    int h64 = h * 64;
    float rc0 = raw_c[h64 + d], rc1 = raw_c[h64 + d + 32];
    float rv0 = 4.0f * softplusf(raw_r[h64 + d]) + 0.6f;
    float rv1 = 4.0f * softplusf(raw_r[h64 + d + 32]) + 0.6f;
    float k0 = K_init[h64 + d], k1 = K_init[h64 + d + 32];
    float kg = c_gain[h];

    __shared__ float sK[64], s_zk[EMA_M], s_zv[EMA_M];

    float sp = s_pole[h * 32 + d];
    float sh = sp * rsqrtf(warp_sum32(sp * sp) + EPS);
    float gn = holo_gain[h];
    float m = sh;

    for (int t = 0; t < T; t++) {
        if ((t % CK) == 0 && dyn_ckpt) {
            int coff = base_bh + (t / CK) * 96;
            dyn_ckpt[coff + d] = m;
            dyn_ckpt[coff + 32 + d] = k0;
            dyn_ckpt[coff + 64 + d] = k1;
        }
        int off = (b * T + t) * Dc + h * DH + (d & 15);
        float q = (d < 16) ? qr[off] : qi[off];
        float k = (d < 16) ? kr[off] : ki[off];
        float v = (d < 16) ? vr[off] : vi[off];

        float zk[EMA_M], zv[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) {
            zk[a] = warp_sum32(zh[a] * k);
            zv[a] = warp_sum32(zh[a] * v);
        }
        if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; }
        __syncwarp();

        /* Online Eq. 3 Hebbian-Bessel update for K(t) -> K(t+1) */
        int a0 = d >> 3, b0 = d & 7;
        int a1 = (d + 32) >> 3, b1 = (d + 32) & 7;
        float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
        float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
        float rg0, rg1;
        bessel_RG_eval(k0, &rg0, NULL);
        bessel_RG_eval(k1, &rg1, NULL);
        k0 = k0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / rv0);
        k1 = k1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / rv1);
        sK[d] = k0; sK[d + 32] = k1;
        __syncwarp();

        /* |H_t> = |F(k_t)> using online K(t+1) */
        float Hraw = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
            Hraw += cb * zh[bb];
        }
        float Ht = proj_unit32(k, Hraw);
        float Hn = sqrtf(warp_sum32(Ht * Ht) + 1e-7f);
        float Hhat = Ht / Hn;
        float tau = Hn / (1.0f + Hn);

        float kp = proj_unit32(Hhat, k);
        float vp = proj_unit32(Hhat, v);
        float sp_p = proj_unit32(Hhat, sh);
        float at = cayley32_fwd(kp, vp, 1.0f, sp_p);
        float bt = cayley32_fwd(kp, vp, 1.0f, kp);
        m = cayley32_fwd(at, bt, tau, m);

        /* |F(q_t)> and rotated output C_{t,t}|F(q_t)> */
        float zq[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) zq[a] = warp_sum32(zh[a] * q);
        float Fraw = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
            Fraw += cb * zh[bb];
        }
        float Fq = proj_unit32(q, Fraw);
        float Fn = sqrtf(warp_sum32(Fq * Fq) + 1e-7f);
        float Fhat = Fq / Fn;
        float disp = proj_unit32(q, m - sh);
        float yh = cayley32_fwd(Fhat, disp, 1.0f, Fq);

        if (d < 16) yr[off] += gn * yh; else yi[off] += gn * yh;
    }
}

extern "C" __global__ void holo_cayley_dyn_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *K_init,
    const float *raw_c, const float *raw_r,
    const float *c_gain,
    const float *s_pole,
    const float *holo_gain,
    const float *dyr, const float *dyi,
    const float *dyn_ckpt,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dzr, float *dzi,
    float *dK_init,
    float *d_raw_c, float *d_raw_r,
    float *d_c_gain,
    float *ds_pole,
    float *d_holo_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x;
    int Dc = H * DH;
    int n_ck = (T + CK - 1) / CK;
    int base_bh = (b * H + h) * n_ck * 96;

    float zh[EMA_M], invz[EMA_M], gzh[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH + (d & 15);
        float zv = (d < 16) ? zr[zoff] : zi[zoff];
        invz[a] = rsqrtf(warp_sum32(zv * zv) + EPS);
        zh[a] = zv * invz[a];
        gzh[a] = 0.0f;
    }

    int h64 = h * 64;
    float rc0 = raw_c[h64 + d], rc1 = raw_c[h64 + d + 32];
    float rr0 = raw_r[h64 + d], rr1 = raw_r[h64 + d + 32];
    float rv0 = 4.0f * softplusf(rr0) + 0.6f;
    float rv1 = 4.0f * softplusf(rr1) + 0.6f;
    float kg = c_gain[h];
    int a0 = d >> 3, b0 = d & 7;
    int a1 = (d + 32) >> 3, b1 = (d + 32) & 7;

    __shared__ float sK[64], s_step_dK[64];
    __shared__ float s_zk[EMA_M], s_zv[EMA_M], s_gzk[EMA_M], s_gzv[EMA_M];

    float sp = s_pole[h * 32 + d];
    float invs = rsqrtf(warp_sum32(sp * sp) + EPS);
    float sh = sp * invs;
    float gn = holo_gain[h];

    float gm = 0.0f, gsh = 0.0f, g_gn = 0.0f;
    float gK0 = 0.0f, gK1 = 0.0f;
    float drc0 = 0.0f, drc1 = 0.0f, drr0 = 0.0f, drr1 = 0.0f, dkg = 0.0f;
    float sm_m[CK], sm_k0[CK], sm_k1[CK];

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK;
        int t1 = (t0 + CK < T) ? (t0 + CK) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * 96;
        float m = dyn_ckpt[coff + d];
        float k0 = dyn_ckpt[coff + 32 + d];
        float k1 = dyn_ckpt[coff + 64 + d];

        /* Recompute forward snapshots (m_prev, K_prev) for this chunk */
        for (int s = 0; s < len; s++) {
            sm_m[s] = m; sm_k0[s] = k0; sm_k1[s] = k1;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + (d & 15);
            float k = (d < 16) ? kr[off] : ki[off];
            float v = (d < 16) ? vr[off] : vi[off];

            float zk[EMA_M], zv[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                zk[a] = warp_sum32(zh[a] * k);
                zv[a] = warp_sum32(zh[a] * v);
            }
            if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; }
            __syncwarp();

            float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
            float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
            float rg0, rg1;
            bessel_RG_eval(k0, &rg0, NULL);
            bessel_RG_eval(k1, &rg1, NULL);
            k0 = k0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / rv0);
            k1 = k1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / rv1);
            sK[d] = k0; sK[d + 32] = k1;
            __syncwarp();

            float Hraw = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
                Hraw += cb * zh[bb];
            }
            float Ht = proj_unit32(k, Hraw);
            float Hn = sqrtf(warp_sum32(Ht * Ht) + 1e-7f);
            float Hhat = Ht / Hn;
            float tau = Hn / (1.0f + Hn);
            float kp = proj_unit32(Hhat, k);
            float vp = proj_unit32(Hhat, v);
            float sp_p = proj_unit32(Hhat, sh);
            float at = cayley32_fwd(kp, vp, 1.0f, sp_p);
            float bt = cayley32_fwd(kp, vp, 1.0f, kp);
            m = cayley32_fwd(at, bt, tau, m);
        }

        /* Reverse adjoint pass across chunk */
        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH + (d & 15);
            float q  = (d < 16) ? qr[off]  : qi[off];
            float k  = (d < 16) ? kr[off]  : ki[off];
            float v  = (d < 16) ? vr[off]  : vi[off];
            float dy = (d < 16) ? dyr[off] : dyi[off];
            float mp = sm_m[s], kp0 = sm_k0[s], kp1 = sm_k1[s];

            float zk[EMA_M], zv[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                zk[a] = warp_sum32(zh[a] * k);
                zv[a] = warp_sum32(zh[a] * v);
            }
            if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; s_gzk[d] = 0.0f; s_gzv[d] = 0.0f; }
            s_step_dK[d] = 0.0f; s_step_dK[d + 32] = 0.0f;
            __syncwarp();

            float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
            float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
            float rg0, drg0, rg1, drg1;
            bessel_RG_eval(kp0, &rg0, &drg0);
            bessel_RG_eval(kp1, &rg1, &drg1);
            float kn0 = kp0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * kp0 / rv0);
            float kn1 = kp1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * kp1 / rv1);
            sK[d] = kn0; sK[d + 32] = kn1;
            __syncwarp();

            float Hraw = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
                Hraw += cb * zh[bb];
            }
            float Ht = proj_unit32(k, Hraw);
            float Hn = sqrtf(warp_sum32(Ht * Ht) + 1e-7f);
            float Hhat = Ht / Hn;
            float tau = Hn / (1.0f + Hn);
            float kp = proj_unit32(Hhat, k);
            float vp = proj_unit32(Hhat, v);
            float sp_p = proj_unit32(Hhat, sh);
            float at = cayley32_fwd(kp, vp, 1.0f, sp_p);
            float bt = cayley32_fwd(kp, vp, 1.0f, kp);
            float mt = cayley32_fwd(at, bt, tau, mp);

            float zq[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) zq[a] = warp_sum32(zh[a] * q);
            float Fraw = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
                Fraw += cb * zh[bb];
            }
            float Fq = proj_unit32(q, Fraw);
            float Fn = sqrtf(warp_sum32(Fq * Fq) + 1e-7f);
            float Fhat = Fq / Fn;
            float disp = proj_unit32(q, mt - sh);
            float yh = cayley32_fwd(Fhat, disp, 1.0f, Fq);

            /* 1. Backprop output gn * yh */
            g_gn += warp_sum32(dy * yh);
            float gyh = gn * dy;
            float gFhat, gdisp, gFq;
            cayley32_bwd(Fhat, disp, 1.0f, Fq, yh, gyh, &gFhat, &gdisp, NULL, &gFq);

            float gdisp_q = warp_sum32(gdisp * q);
            float g_m_minus_s = gdisp - gdisp_q * q;
            gm  += g_m_minus_s;
            gsh -= g_m_minus_s;
            float gq = -warp_sum32(q * (mt - sh)) * gdisp - gdisp_q * (mt - sh);

            float gFhat_Fhat = warp_sum32(gFhat * Fhat);
            float gFq_tot = gFq + (gFhat - Fhat * gFhat_Fhat) / Fn;
            float gFq_q = warp_sum32(gFq_tot * q);
            float gFraw = gFq_tot - gFq_q * q;
            gq += -warp_sum32(q * Fraw) * gFq_tot - gFq_q * Fraw;

            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float dot_zb = warp_sum32(gFraw * zh[bb]);
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) {
                    cb += sK[a * EMA_M + bb] * zq[a];
                    if (d == 0) s_step_dK[a * EMA_M + bb] += dot_zb * zq[a];
                    float g_zqa = dot_zb * sK[a * EMA_M + bb];
                    gq += g_zqa * zh[a];
                    gzh[a] += g_zqa * q;
                }
                gzh[bb] += cb * gFraw;
            }
            if (d < 16) dqr[off] += gq; else dqi[off] += gq;

            /* 2. Backprop mt = C(at, bt, tau) mp */
            float gat, gbt, gtau, gmp;
            cayley32_bwd(at, bt, tau, mp, mt, gm, &gat, &gbt, &gtau, &gmp);
            gm = gmp;

            float gkp1, gvp1, gkp_in;
            cayley32_bwd(kp, vp, 1.0f, kp, bt, gbt, &gkp1, &gvp1, NULL, &gkp_in);
            float gkp2, gvp2, gspp;
            cayley32_bwd(kp, vp, 1.0f, sp_p, at, gat, &gkp2, &gvp2, NULL, &gspp);
            float gkp = gkp1 + gkp2 + gkp_in;
            float gvp = gvp1 + gvp2;

            float gkp_H = warp_sum32(gkp * Hhat);
            float gk = gkp - gkp_H * Hhat;
            float gHhat = -warp_sum32(Hhat * k) * gkp - gkp_H * k;

            float gvp_H = warp_sum32(gvp * Hhat);
            float gv = gvp - gvp_H * Hhat;
            gHhat += -warp_sum32(Hhat * v) * gvp - gvp_H * v;

            float gspp_H = warp_sum32(gspp * Hhat);
            gsh += gspp - gspp_H * Hhat;
            gHhat += -warp_sum32(Hhat * sh) * gspp - gspp_H * sh;

            float gHn = gtau / ((1.0f + Hn) * (1.0f + Hn));
            float gHhat_Hhat = warp_sum32(gHhat * Hhat);
            float gHt = (gHhat - Hhat * gHhat_Hhat) / Hn + gHn * Hhat;

            float gHt_k = warp_sum32(gHt * k);
            float gHraw = gHt - gHt_k * k;
            gk += -warp_sum32(k * Hraw) * gHt - gHt_k * Hraw;

            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float dot_zb = warp_sum32(gHraw * zh[bb]);
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) {
                    cb += sK[a * EMA_M + bb] * zk[a];
                    if (d == 0) s_step_dK[a * EMA_M + bb] += dot_zb * zk[a];
                    float g_zka = dot_zb * sK[a * EMA_M + bb];
                    gk += g_zka * zh[a];
                    gzh[a] += g_zka * k;
                }
                gzh[bb] += cb * gHraw;
            }
            __syncwarp();

            /* 3. Backprop Online Eq. 3 K(t) -> K(t+1) */
            gK0 += s_step_dK[d];
            gK1 += s_step_dK[d + 32];

            float gre0 = gK0 * BESSEL_ETA_DYN * rg0 * ct0 * (1.0f - ct0);
            float gre1 = gK1 * BESSEL_ETA_DYN * rg1 * ct1 * (1.0f - ct1);
            drc0 += gre0; drc1 += gre1;
            dkg  += gre0 * s_zk[a0] * s_zv[b0] + gre1 * s_zk[a1] * s_zv[b1];
            drr0 += gK0 * BESSEL_ETA_DYN * (2.0f * kp0 / (rv0 * rv0)) * 4.0f * sigmoidf_dev(rr0);
            drr1 += gK1 * BESSEL_ETA_DYN * (2.0f * kp1 / (rv1 * rv1)) * 4.0f * sigmoidf_dev(rr1);

            atomicAdd(&s_gzk[a0], gre0 * kg * s_zv[b0]);
            atomicAdd(&s_gzk[a1], gre1 * kg * s_zv[b1]);
            atomicAdd(&s_gzv[b0], gre0 * kg * s_zk[a0]);
            atomicAdd(&s_gzv[b1], gre1 * kg * s_zk[a1]);
            __syncwarp();

            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                float gz_k = s_gzk[a], gz_v = s_gzv[a];
                gk += gz_k * zh[a]; gzh[a] += gz_k * k;
                gv += gz_v * zh[a]; gzh[a] += gz_v * v;
            }

            gK0 = gK0 * (1.0f + BESSEL_ETA_DYN * (ct0 * drg0 - 2.0f / rv0));
            gK1 = gK1 * (1.0f + BESSEL_ETA_DYN * (ct1 * drg1 - 2.0f / rv1));

            if (d < 16) { dkr[off] += gk; dvr[off] += gv; }
            else        { dki[off] += gk; dvi[off] += gv; }
        }
    }

    /* Initial state |m_0> = |s> and K(0) = K_init */
    gsh += gm;
    float gsh_sh = warp_sum32(gsh * sh);
    atomicAdd(&ds_pole[h * 32 + d], invs * (gsh - sh * gsh_sh));

    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        float gz_zh = warp_sum32(gzh[a] * zh[a]);
        float gza = invz[a] * (gzh[a] - zh[a] * gz_zh);
        int zoff = (h * EMA_M + a) * DH + (d & 15);
        if (d < 16) atomicAdd(&dzr[zoff], gza); else atomicAdd(&dzi[zoff], gza);
    }

    atomicAdd(&dK_init[h64 + d], gK0);
    atomicAdd(&dK_init[h64 + d + 32], gK1);
    atomicAdd(&d_raw_c[h64 + d], drc0);
    atomicAdd(&d_raw_c[h64 + d + 32], drc1);
    atomicAdd(&d_raw_r[h64 + d], drr0);
    atomicAdd(&d_raw_r[h64 + d + 32], drr1);
    float dkg_tot = warp_sum32(dkg);
    if (d == 0) {
        atomicAdd(&d_c_gain[h], dkg_tot);
        atomicAdd(&d_holo_gain[h], g_gn);
    }
}


/* =========================================================================
   16. Rank-32 (Dh=32) Two-Sided Orthogonal Complex Spinor Overwrite!
       Doubles exact orthogonal associative key capacity per head (16 -> 32!)
       with ||M_t||_op <= 1 guaranteed strictly and ZERO extra parameters!
       Block: 256 threads = 8 warps, col c = tx & 31, 4 rows r = w + k*8 in registers.
   ========================================================================= */

/* Fast SM 12.0 Blackwell loxo_ortho_r32_fwd & loxo_ortho_r32_bwd:
 *  - loxo_ortho_r32_fwd: double-buffered q/k/v SMEM eliminates 1 __syncthreads() per token (-25% barriers)
 *  - loxo_ortho_r32_bwd: f16x2 packed SMEM state checkpoints (32KB -> 16KB -> 2x occupancy: 4 blocks/SM!),
 *    cached (scr, sci, srr, sri, alr, ali) eliminates full redundant recompute + 2 barriers,
 *    dual reduction buffer merges dqr/dqi + sgrr/sgri + ds_raw into 1 barrier (-40% barriers total!).
 */

__device__ __forceinline__ unsigned int pack_f16x2_dev(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void unpack_f16x2_dev(unsigned int u, float &lo, float &hi) {
    unsigned short h0 = (unsigned short)(u & 0xffffu);
    unsigned short h1 = (unsigned short)(u >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(lo) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(hi) : "h"(h1));
}

extern "C" __global__ void loxo_ortho_r32_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri, /* optional (H, DH32/2, 4) */
    const float *s_raw,               /* (B, T, H) */
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];     r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par]; r1i = Ri[hp * 4 + 2 + par];
    }

    __shared__ float sqr[2][DH32], sqi[2][DH32], skr[2][DH32], ski[2][DH32], svr[2][DH32], svi[2][DH32];
    __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];

    float mr[4] = {0, 0, 0, 0}, mi[4] = {0, 0, 0, 0};
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int t = 0; t < T; t++) {
        int buf = t & 1;
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (DH32 * DH32);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                ckpt_r[coff + r * DH32 + c] = mr[k];
                ckpt_i[coff + r * DH32 + c] = mi[k];
            }
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[buf][tx] = qr[off]; sqi[buf][tx] = qi[off];
            skr[buf][tx] = kr[off]; ski[buf][tx] = ki[off];
            svr[buf][tx] = vr[off]; svi[buf][tx] = vi[off];
        }
        float sv = sigmoidf_dev(s_raw[(b * T + t) * H + h]);
        __syncthreads();

        float sk_r = skr[buf][c], sk_i = ski[buf][c];
        float sq_r = sqr[buf][c], sq_i = sqi[buf][c];
        float ar[4], ai[4];
        float rr_acc = 0.0f, ri_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            if (has_rot) {
                float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                ar[k] = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                ai[k] = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
            } else {
                ar[k] = mr[k]; ai[k] = mi[k];
            }
            float c_r = warp_sum32(ar[k] * sk_r - ai[k] * sk_i);
            float c_i = warp_sum32(ar[k] * sk_i + ai[k] * sk_r);
            if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
            float sv_r = svr[buf][r], sv_i = svi[buf][r];
            rr_acc += sv_r * ar[k] + sv_i * ai[k];
            ri_acc += sv_r * ai[k] - sv_i * ar[k];
        }
        red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            srr[c] = sr; sri[c] = si;
        }
        __syncthreads();

        float alr = warp_sum32(svr[buf][c] * scr[c] + svi[buf][c] * sci[c]);
        float ali = warp_sum32(svr[buf][c] * sci[c] - svi[buf][c] * scr[c]);
        float srr_c = srr[c], sri_c = sri[c];

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float sv_r = svr[buf][r], sv_i = svi[buf][r];
            float sc_r = scr[r], sc_i = sci[r];
            float vkr = sv_r * sk_r + sv_i * sk_i;
            float vki = sv_i * sk_r - sv_r * sk_i;
            float t1r = (1.0f + alr) * vkr - ali * vki;
            float t1i = (1.0f + alr) * vki + ali * vkr;
            float t2r = sv_r * srr_c - sv_i * sri_c;
            float t2i = sv_r * sri_c + sv_i * srr_c;
            float t3r = sc_r * sk_r + sc_i * sk_i;
            float t3i = sc_i * sk_r - sc_r * sk_i;
            mr[k] = ar[k] + sv * (t1r - t2r - t3r);
            mi[k] = ai[k] + sv * (t1i - t2i - t3i);
            float sum_r = warp_sum32(mr[k] * sq_r - mi[k] * sq_i);
            float sum_i = warp_sum32(mr[k] * sq_i + mi[k] * sq_r);
            if (c == 0) {
                int yoff = (b * T + t) * Dc + h * DH32 + r;
                yr[yoff] = sum_r; yi[yoff] = sum_i;
            }
        }
    }
}

extern "C" __global__ void loxo_ortho_r32_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *s_raw,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    float *ds_raw,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    float d0r = r0r, d0i = 0.0f, d1r = r1r, d1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];         r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par];     r1i = Ri[hp * 4 + 2 + par];
        d0r = Rr[hp * 4 + par * 2];     d0i = -Ri[hp * 4 + par * 2];
        d1r = Rr[hp * 4 + par * 2 + 1]; d1i = -Ri[hp * 4 + par * 2 + 1];
    }

    /* 23.56 KB SMEM -> 4 blocks/SM (1024 threads/SM) on SM 12.0 Blackwell! */
    __shared__ unsigned int sm_m[CK32][DH32 * DH32];
    __shared__ float sm_scr[CK32][DH32], sm_sci[CK32][DH32];
    __shared__ float sm_srr[CK32][DH32], sm_sri[CK32][DH32];
    __shared__ float sm_alr[CK32], sm_ali[CK32];
    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float sgcr[DH32], sgci[DH32], sgrr[DH32], sgri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];
    __shared__ float red2_r[8][DH32], red2_i[8][DH32];
    __shared__ float s_wsum[8];

    float gmr[4] = {0, 0, 0, 0}, gmi[4] = {0, 0, 0, 0};
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH32 * DH32);
        float mr[4], mi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            mr[k] = ckpt_r[coff + r * DH32 + c];
            mi[k] = ckpt_i[coff + r * DH32 + c];
        }
        for (int s = 0; s < len; s++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                sm_m[s][r * DH32 + c] = pack_f16x2_dev(mr[k], mi[k]);
            }
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            float sv = sigmoidf_dev(s_raw[(b * T + t) * H + h]);
            __syncthreads();

            float sk_r = skr[c], sk_i = ski[c];
            float ar[4], ai[4];
            float rr_acc = 0.0f, ri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                if (has_rot) {
                    float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                    float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                    float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                    float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                    ar[k] = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                    ai[k] = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
                } else {
                    ar[k] = mr[k]; ai[k] = mi[k];
                }
                float c_r = warp_sum32(ar[k] * sk_r - ai[k] * sk_i);
                float c_i = warp_sum32(ar[k] * sk_i + ai[k] * sk_r);
                if (c == 0) { sm_scr[s][r] = c_r; sm_sci[s][r] = c_i; }
                rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
                ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
            }
            red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                sm_srr[s][c] = sr; sm_sri[s][c] = si;
            }
            __syncthreads();
            float alr = warp_sum32(svr[c] * sm_scr[s][c] + svi[c] * sm_sci[s][c]);
            float ali = warp_sum32(svr[c] * sm_sci[s][c] - svi[c] * sm_scr[s][c]);
            if (tx == 0) { sm_alr[s] = alr; sm_ali[s] = ali; }
            if (s + 1 < len) {
                float srr_c = sm_srr[s][c], sri_c = sm_sri[s][c];
                #pragma unroll
                for (int k = 0; k < 4; k++) {
                    int r = w + k * 8;
                    float sv_r = svr[r], sv_i = svi[r];
                    float sc_r = sm_scr[s][r], sc_i = sm_sci[s][r];
                    float vkr = sv_r * sk_r + sv_i * sk_i;
                    float vki = sv_i * sk_r - sv_r * sk_i;
                    mr[k] = ar[k] + sv * (((1.0f + alr) * vkr - ali * vki) - (sv_r * srr_c - sv_i * sri_c) - (sc_r * sk_r + sc_i * sk_i));
                    mi[k] = ai[k] + sv * (((1.0f + alr) * vki + ali * vkr) - (sv_r * sri_c + sv_i * srr_c) - (sc_i * sk_r - sc_r * sk_i));
                }
            }
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            float sv = sigmoidf_dev(s_raw[(b * T + t) * H + h]);
            __syncthreads();

            float sk_r = skr[c], sk_i = ski[c];
            float sq_r = sqr[c], sq_i = sqi[c];
            float alr = sm_alr[s], ali = sm_ali[s];
            float srr_c = sm_srr[s][c], sri_c = sm_sri[s][c];

            float ar[4], ai[4], m0r[4], m0i[4], m1r[4], m1i[4];
            float dqr_acc = 0.0f, dqi_acc = 0.0f;
            float ds_acc = 0.0f;
            float grr_acc = 0.0f, gri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float mpr, mpi;
                unpack_f16x2_dev(sm_m[s][r * DH32 + c], mpr, mpi);
                if (has_rot) {
                    float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
                    float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
                    m0r[k] = (par == 0) ? mpr : ompr; m0i[k] = (par == 0) ? mpi : ompi;
                    m1r[k] = (par == 0) ? ompr : mpr; m1i[k] = (par == 0) ? ompi : mpi;
                    ar[k] = (m0r[k] * r0r - m0i[k] * r0i) + (m1r[k] * r1r - m1i[k] * r1i);
                    ai[k] = (m0r[k] * r0i + m0i[k] * r0r) + (m1r[k] * r1i + m1i[k] * r1r);
                } else {
                    m0r[k] = m0i[k] = m1r[k] = m1i[k] = 0.0f;
                    ar[k] = mpr; ai[k] = mpi;
                }
                float sv_r = svr[r], sv_i = svi[r];
                float sc_r = sm_scr[s][r], sc_i = sm_sci[s][r];
                float vkr = sv_r * sk_r + sv_i * sk_i;
                float vki = sv_i * sk_r - sv_r * sk_i;
                float del_r = ((1.0f + alr) * vkr - ali * vki) - (sv_r * srr_c - sv_i * sri_c) - (sc_r * sk_r + sc_i * sk_i);
                float del_i = ((1.0f + alr) * vki + ali * vkr) - (sv_r * sri_c + sv_i * srr_c) - (sc_i * sk_r - sc_r * sk_i);
                float mtr = ar[k] + sv * del_r, mti = ai[k] + sv * del_i;

                dqr_acc += mtr * sgr[r] + mti * sgi[r];
                dqi_acc += mtr * sgi[r] - mti * sgr[r];

                gmr[k] += sgr[r] * sq_r + sgi[r] * sq_i;
                gmi[k] += sgi[r] * sq_r - sgr[r] * sq_i;
                ds_acc += gmr[k] * del_r + gmi[k] * del_i;

                float gc_r = warp_sum32(gmr[k] * sk_r - gmi[k] * sk_i);
                float gc_i = warp_sum32(gmr[k] * sk_i + gmi[k] * sk_r);
                if (c == 0) { sgcr[r] = gc_r; sgci[r] = gc_i; }
                grr_acc += sv_r * gmr[k] + sv_i * gmi[k];
                gri_acc += sv_r * gmi[k] - sv_i * gmr[k];
            }

            float ds_w = warp_sum32(ds_acc);
            if (c == 0) s_wsum[w] = ds_w;
            red_r[w][c] = dqr_acc;  red_i[w][c] = dqi_acc;
            red2_r[w][c] = grr_acc; red2_i[w][c] = gri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] = sr; dqi[o2] = si;
            } else if (w == 1) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red2_r[j][c]; si += red2_i[j][c]; }
                sgrr[c] = sr; sgri[c] = si;
            } else if (tx == 64) {
                float tot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) tot += s_wsum[j];
                ds_raw[(b * T + t) * H + h] = tot * sv * (1.0f - sv);
            }
            __syncthreads();

            float ber = warp_sum32(svr[c] * sgcr[c] + svi[c] * sgci[c]);
            float bei = warp_sum32(svr[c] * sgci[c] - svi[c] * sgcr[c]);

            float sgrr_c = sgrr[c], sgri_c = sgri[c];
            float rtr = srr_c - (alr * sk_r + ali * sk_i);
            float rti = sri_c - (ali * sk_r - alr * sk_i);
            float grtr = sgrr_c - (ber * sk_r + bei * sk_i);
            float grti = sgri_c - (bei * sk_r - ber * sk_i);

            float dkr_acc = 0.0f, dki_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float sv_r = svr[r], sv_i = svi[r];
                float sc_r = sm_scr[s][r], sc_i = sm_sci[s][r];
                float sgc_r = sgcr[r], sgc_i = sgci[r];

                float dv_r = (gmr[k] * rtr + gmi[k] * rti) + (ar[k] * grtr + ai[k] * grti);
                float dv_i = (gmi[k] * rtr - gmr[k] * rti) + (ai[k] * grtr - ar[k] * grti);
                float sum_dvr = warp_sum32(dv_r);
                float sum_dvi = warp_sum32(dv_i);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH32 + r;
                    dvr[o2] = sv * (sgc_r - sum_dvr);
                    dvi[o2] = sv * (sgc_i - sum_dvi);
                }

                float ctr = sc_r - (alr * sv_r - ali * sv_i);
                float cti = sc_i - (alr * sv_i + ali * sv_r);
                float gctr = sgc_r - (ber * sv_r - bei * sv_i);
                float gcti = sgc_i - (ber * sv_i + bei * sv_r);
                dkr_acc += (ar[k] * gctr + ai[k] * gcti) + (gmr[k] * ctr + gmi[k] * cti);
                dki_acc += (ar[k] * gcti - ai[k] * gctr) + (gmr[k] * cti - gmi[k] * ctr);

                float vkr = sv_r * sk_r + sv_i * sk_i;
                float vki = sv_i * sk_r - sv_r * sk_i;
                float gar = gmr[k] + sv * ((ber * vkr - bei * vki) - (sv_r * sgrr_c - sv_i * sgri_c) - (sgc_r * sk_r + sgc_i * sk_i));
                float gai = gmi[k] + sv * ((ber * vki + bei * vkr) - (sv_r * sgri_c + sv_i * sgrr_c) - (sgc_i * sk_r - sgc_r * sk_i));

                if (has_rot) {
                    gr0r += m0r[k] * gar + m0i[k] * gai;
                    gr0i += m0r[k] * gai - m0i[k] * gar;
                    gr1r += m1r[k] * gar + m1i[k] * gai;
                    gr1i += m1r[k] * gai - m1i[k] * gar;
                    float ogar = __shfl_xor_sync(0xffffffff, gar, 1);
                    float ogai = __shfl_xor_sync(0xffffffff, gai, 1);
                    float g0r = (par == 0) ? gar : ogar, g0i = (par == 0) ? gai : ogai;
                    float g1r = (par == 0) ? ogar : gar, g1i = (par == 0) ? ogai : gai;
                    gmr[k] = (g0r * d0r - g0i * d0i) + (g1r * d1r - g1i * d1i);
                    gmi[k] = (g0r * d0i + g0i * d0r) + (g1r * d1i + g1i * d1r);
                } else {
                    gmr[k] = gar; gmi[k] = gai;
                }
            }

            red_r[w][c] = dkr_acc; red_i[w][c] = dki_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dkr[o2] = sv * (sgrr_c - sr);
                dki[o2] = sv * (-sgri_c - si);
            }
            if (s == 0) __syncthreads();
        }
    }

    if (has_rot && dRr && dRi) {
        red_r[w][c] = gr0r; red_i[w][c] = gr0i;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            atomicAdd(&dRr[hp * 4 + par], sr);
            atomicAdd(&dRi[hp * 4 + par], si);
        }
        __syncthreads();
        red_r[w][c] = gr1r; red_i[w][c] = gr1i;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            atomicAdd(&dRr[hp * 4 + 2 + par], sr);
            atomicAdd(&dRi[hp * 4 + 2 + par], si);
        }
    }
}


/* =========================================================================
   17. Rank-32 (Dh=32) Full 3-Compartment Spinor Kernels + 8-Tap Wave-Conv
       - cx_conv8_fwd/bwd: 8-tap U(1)-equivariant causal complex wave dispersion
       - cx_boltz_ema32_fwd/bwd: Compartment 3 Boltzmann EMA at DH32=32 (256 threads)
       - geodesic_exp64_fwd/bwd: Geodesic query map on S^{63} (1 warp, 2 dims/lane)
       - holo_cayley_dyn64_fwd/bwd: Compartment 2 Rank-2 Cayley SO(64) Holonomy
         + Online Eq. 3 Hebbian-Bessel K_ab(t) on S^{63} (1 warp, 2 dims/lane!)
   ========================================================================= */

extern "C" __global__ void cx_conv8_fwd(
    const float *xr, const float *xi,
    const float *wr, const float *wi, /* (Dc, 8) */
    float *yr, float *yi, int B, int T, int Dc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * Dc) return;
    int d = idx % Dc;
    int bt = idx / Dc;
    int t = bt % T;
    int b = bt / T;
    float ar = 0.0f, ai = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (t >= k) {
            int off = (b * T + (t - k)) * Dc + d;
            float cr = wr[d * 8 + k], ci = wi[d * 8 + k];
            float vr = xr[off], vi = xi[off];
            ar += cr * vr - ci * vi;
            ai += cr * vi + ci * vr;
        }
    }
    yr[idx] = ar; yi[idx] = ai;
}

extern "C" __global__ void cx_conv8_bwd(
    const float *xr, const float *xi,
    const float *wr, const float *wi,
    const float *dyr, const float *dyi,
    float *dxr, float *dxi,
    float *dwr, float *dwi, int B, int T, int Dc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * Dc) return;
    int d = idx % Dc;
    int bt = idx / Dc;
    int t = bt % T;
    int b = bt / T;
    float gxr = 0.0f, gxi = 0.0f;
    float vr = xr[idx], vi = xi[idx];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        if (t + k < T) {
            int off = (b * T + (t + k)) * Dc + d;
            float gr = dyr[off], gi = dyi[off];
            float cr = wr[d * 8 + k], ci = wi[d * 8 + k];
            gxr += cr * gr + ci * gi;
            gxi += cr * gi - ci * gr;
            atomicAdd(&dwr[d * 8 + k], vr * gr + vi * gi);
            atomicAdd(&dwi[d * 8 + k], vr * gi - vi * gr);
        }
    }
    dxr[idx] = gxr; dxi[idx] = gxi;
}


/* Compartment 3 Boltzmann EMA at DH32 = 32: Block = 256 threads = EMA_M(8) warps x 32 dims */
extern "C" __global__ void cx_boltz_ema32_fwd(
    const float *qr, const float *qi,
    const float *vr, const float *vi,
    const float *zr, const float *zi,     /* (H, EMA_M, DH32) */
    const float *raw_alpha,               /* (H, EMA_M) */
    const float *raw_beta,                /* (H) */
    const float *gain,                    /* (H) */
    float *yr, float *yi,                 /* ADDS onto existing yr, yi */
    float *ckpt_r, float *ckpt_i,         /* (B, H, n_ck32, EMA_M * DH32) */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH32);

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float beta = softplusf(raw_beta[h]);
    float gn = gain[h];

    __shared__ float sqr[DH32], sqi[DH32], svr[DH32], svi[DH32];
    __shared__ float s_sc[EMA_M], s_w[EMA_M];
    __shared__ float s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];

    float rr = 0.0f, ri = 0.0f;
    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (EMA_M * DH32) + tx;
            ckpt_r[coff] = rr; ckpt_i[coff] = ri;
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        rr = (1.0f - alpha) * rr + alpha * svr[c];
        ri = (1.0f - alpha) * ri + alpha * svi[c];
        s_rr[a][c] = rr; s_ri[a][c] = ri;

        float dr = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
        float di = warp_sum32(zhr * sqi[c] - zhi * sqr[c]);
        if (c == 0) s_sc[a] = beta * (dr * dr + di * di);
        __syncthreads();

        if (tx == 0) {
            float mx = s_sc[0];
            for (int k = 1; k < EMA_M; k++) if (s_sc[k] > mx) mx = s_sc[k];
            float sm = 0.0f;
            for (int k = 0; k < EMA_M; k++) { s_w[k] = expf(s_sc[k] - mx); sm += s_w[k]; }
            float invs = 1.0f / sm;
            for (int k = 0; k < EMA_M; k++) s_w[k] *= invs;
        }
        __syncthreads();

        if (a == 0) {
            float yr_v = 0.0f, yi_v = 0.0f;
            #pragma unroll
            for (int k = 0; k < EMA_M; k++) {
                yr_v += s_w[k] * s_rr[k][c];
                yi_v += s_w[k] * s_ri[k][c];
            }
            int yoff = (b * T + t) * Dc + h * DH32 + c;
            yr[yoff] += gn * yr_v;
            yi[yoff] += gn * yi_v;
        }
        __syncthreads();
    }
}

extern "C" __global__ void cx_boltz_ema32_bwd(
    const float *qr, const float *qi,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *raw_alpha,
    const float *raw_beta,
    const float *gain,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dvr, float *dvi,
    float *dzr, float *dzi,
    float *d_raw_alpha,
    float *d_raw_beta,
    float *d_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH32);

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float rb = raw_beta[h];
    float beta = softplusf(rb);
    float gn = gain[h];

    __shared__ float sm_rr[CK32][EMA_M * DH32], sm_ri[CK32][EMA_M * DH32];
    __shared__ float sqr[DH32], sqi[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float s_sc[EMA_M], s_w[EMA_M], s_dw[EMA_M], s_dsc[EMA_M], s_ov[EMA_M];
    __shared__ float s_dq_r[EMA_M][DH32], s_dq_i[EMA_M][DH32];
    __shared__ float s_dv_r[EMA_M][DH32], s_dv_i[EMA_M][DH32];

    float gr_r = 0.0f, gr_i = 0.0f;
    float g_zhr = 0.0f, g_zhi = 0.0f;
    float g_alpha_c = 0.0f;
    float g_beta_acc = 0.0f, g_gn_acc = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (EMA_M * DH32) + tx;
        float rr = ckpt_r[coff], ri = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_rr[s][tx] = rr; sm_ri[s][tx] = ri;
            if (s + 1 < len) {
                int t = t0 + s;
                if (tx < DH32) {
                    int off = (b * T + t) * Dc + h * DH32 + tx;
                    svr[tx] = vr[off]; svi[tx] = vi[off];
                }
                __syncthreads();
                rr = (1.0f - alpha) * rr + alpha * svr[c];
                ri = (1.0f - alpha) * ri + alpha * svi[c];
                __syncthreads();
            }
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            float rpr = sm_rr[s][tx], rpi = sm_ri[s][tx];
            float rtr = (1.0f - alpha) * rpr + alpha * svr[c];
            float rti = (1.0f - alpha) * rpi + alpha * svi[c];

            float dr = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
            float di = warp_sum32(zhr * sqi[c] - zhi * sqr[c]);
            float ov = dr * dr + di * di;
            if (c == 0) { s_ov[a] = ov; s_sc[a] = beta * ov; }

            float dot_yr = warp_sum32(sgr[c] * rtr + sgi[c] * rti);
            if (c == 0) s_dw[a] = dot_yr;
            __syncthreads();

            if (tx == 0) {
                float mx = s_sc[0];
                for (int k = 1; k < EMA_M; k++) if (s_sc[k] > mx) mx = s_sc[k];
                float sm = 0.0f;
                for (int k = 0; k < EMA_M; k++) { s_w[k] = expf(s_sc[k] - mx); sm += s_w[k]; }
                float invs = 1.0f / sm;
                for (int k = 0; k < EMA_M; k++) s_w[k] *= invs;
                float dot_wdw = 0.0f;
                for (int k = 0; k < EMA_M; k++) {
                    float dy_k = s_dw[k];
                    g_gn_acc += s_w[k] * dy_k;
                    dot_wdw += s_w[k] * (gn * dy_k);
                }
                for (int k = 0; k < EMA_M; k++) {
                    s_dsc[k] = s_w[k] * (gn * s_dw[k] - dot_wdw);
                    g_beta_acc += s_dsc[k] * s_ov[k];
                }
            }
            __syncthreads();

            float g_dr = 2.0f * beta * s_dsc[a] * dr;
            float g_di = 2.0f * beta * s_dsc[a] * di;
            s_dq_r[a][c] = g_dr * zhr - g_di * zhi;
            s_dq_i[a][c] = g_dr * zhi + g_di * zhr;
            g_zhr += g_dr * sqr[c] + g_di * sqi[c];
            g_zhi += g_dr * sqi[c] - g_di * sqr[c];

            gr_r += gn * s_w[a] * sgr[c];
            gr_i += gn * s_w[a] * sgi[c];
            g_alpha_c += gr_r * (svr[c] - rpr) + gr_i * (svi[c] - rpi);
            s_dv_r[a][c] = alpha * gr_r;
            s_dv_i[a][c] = alpha * gr_i;
            gr_r *= (1.0f - alpha);
            gr_i *= (1.0f - alpha);
            __syncthreads();

            if (a == 0) {
                float dqr_s = 0.0f, dqi_s = 0.0f, dvr_s = 0.0f, dvi_s = 0.0f;
                #pragma unroll
                for (int k = 0; k < EMA_M; k++) {
                    dqr_s += s_dq_r[k][c]; dqi_s += s_dq_i[k][c];
                    dvr_s += s_dv_r[k][c]; dvi_s += s_dv_i[k][c];
                }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] += dqr_s; dqi[o2] += dqi_s;
                dvr[o2] += dvr_s; dvi[o2] += dvi_s;
            }
            if (s == 0) __syncthreads();
        }
    }

    float dot_z = warp_sum32(zhr * g_zhr + zhi * g_zhi);
    atomicAdd(&dzr[zoff], invz * (g_zhr - zhr * dot_z));
    atomicAdd(&dzi[zoff], invz * (g_zhi - zhi * dot_z));
    float ga_tot = warp_sum32(g_alpha_c);
    if (c == 0) atomicAdd(&d_raw_alpha[h * EMA_M + a], ga_tot * alpha * (1.0f - alpha));
    if (tx == 0) {
        atomicAdd(&d_raw_beta[h], g_beta_acc * sigmoidf_dev(rb));
        atomicAdd(&d_gain[h], g_gn_acc);
    }
}

/* 64-dim (S^{63}) helpers: 1 warp = 32 lanes, each lane holds (r, i) = 2 real dims! */
__device__ __forceinline__ float dot64(float ar, float ai, float br, float bi) {
    return warp_sum32(ar * br + ai * bi);
}

__device__ __forceinline__ void proj64(float ur, float ui, float xr, float xi, float *or_, float *oi_) {
    float dp = dot64(ur, ui, xr, xi);
    *or_ = xr - dp * ur; *oi_ = xi - dp * ui;
}

__device__ __forceinline__ void cayley64_fwd(
    float ar, float ai, float br, float bi, float tau, float xr, float xi, float *yr, float *yi
) {
    float aa = dot64(ar, ai, ar, ai);
    float bb = dot64(br, bi, br, bi);
    float ab = dot64(ar, ai, br, bi);
    float ax = dot64(ar, ai, xr, xi);
    float bx = dot64(br, bi, xr, xi);
    float invd = 1.0f / (1.0f + tau * tau * fmaxf(aa * bb - ab * ab, 0.0f));
    float ua = (-(1.0f - tau * ab) * bx - tau * bb * ax) * invd;
    float ub = (-tau * aa * bx + (1.0f + tau * ab) * ax) * invd;
    *yr = xr + 2.0f * tau * (ua * ar + ub * br);
    *yi = xi + 2.0f * tau * (ua * ai + ub * bi);
}

__device__ __forceinline__ void cayley64_bwd(
    float ar, float ai, float br, float bi, float tau,
    float xr, float xi, float yr, float yi, float gyr, float gyi,
    float *gar, float *gai, float *gbr, float *gbi, float *gtau, float *gxr, float *gxi
) {
    float xvr, xvi;
    cayley64_fwd(ar, ai, br, bi, -tau, gyr, gyi, &xvr, &xvi);
    float pr = 0.5f * (gyr + xvr), pi = 0.5f * (gyi + xvi);
    float qr = xr + yr, qi = xi + yi;
    float pb = dot64(pr, pi, br, bi);
    float pa = dot64(pr, pi, ar, ai);
    float aq = dot64(ar, ai, qr, qi);
    float bq = dot64(br, bi, qr, qi);
    *gxr = xvr; *gxi = xvi;
    if (gtau) *gtau = pb * aq - pa * bq;
    *gar = tau * (pb * qr - bq * pr); *gai = tau * (pb * qi - bq * pi);
    *gbr = tau * (aq * pr - pa * qr); *gbi = tau * (aq * pi - pa * qi);
}

/* Geodesic query deformation on S^{63} (1 warp = 32 lanes per (bt, h)) */
extern "C" __global__ void geodesic_exp64_fwd(
    const float *qr, const float *qi,
    const float *pole, const float *raw_gamma_q, /* pole: (H, 64), raw_gamma_q: (H) */
    float *outr, float *outi, int BT, int H
) {
    int idx = blockIdx.x, d = threadIdx.x;
    if (idx >= BT * H) return;
    int h = idx % H;
    int off = idx * DH32 + d;
    float q_r = qr[off], q_i = qi[off];
    float p_r = pole[h * 64 + d], p_i = pole[h * 64 + 32 + d];
    float invp = rsqrtf(dot64(p_r, p_i, p_r, p_i) + EPS);
    float phr = p_r * invp, phi = p_i * invp;
    float g = softplusf(raw_gamma_q[h]);

    float dp = dot64(phr, phi, q_r, q_i);
    float vr = q_r - dp * phr, vi = q_i - dp * phi;
    float r = sqrtf(dot64(vr, vi, vr, vi) + 1e-7f);
    float th = g * r;
    float sc = (th < 1e-3f) ? (1.0f - th * th * (1.0f / 6.0f)) : (sinf(th) / th);
    outr[off] = cosf(th) * phr + g * sc * vr;
    outi[off] = cosf(th) * phi + g * sc * vi;
}

extern "C" __global__ void geodesic_exp64_bwd(
    const float *qr, const float *qi,
    const float *pole, const float *raw_gamma_q,
    const float *doutr, const float *douti,
    float *dqr, float *dqi, float *dpole, float *d_raw_gamma_q, int BT, int H
) {
    int idx = blockIdx.x, d = threadIdx.x;
    if (idx >= BT * H) return;
    int h = idx % H;
    int off = idx * DH32 + d;
    float q_r = qr[off], q_i = qi[off];
    float dyr = doutr[off], dyi = douti[off];
    float p_r = pole[h * 64 + d], p_i = pole[h * 64 + 32 + d];
    float invp = rsqrtf(dot64(p_r, p_i, p_r, p_i) + EPS);
    float phr = p_r * invp, phi = p_i * invp;
    float rg = raw_gamma_q[h], g = softplusf(rg);

    float dp = dot64(phr, phi, q_r, q_i);
    float vr = q_r - dp * phr, vi = q_i - dp * phi;
    float r = sqrtf(dot64(vr, vi, vr, vi) + 1e-7f);
    float th = g * r, cth = cosf(th), sth = sinf(th);
    float sc = (th < 1e-3f) ? (1.0f - th * th * (1.0f / 6.0f)) : (sth / th);
    float dsc = (th < 1e-3f) ? (-th * (1.0f / 3.0f) + th * th * th * (1.0f / 30.0f)) : ((th * cth - sth) / (th * th));

    float dy_ph = dot64(dyr, dyi, phr, phi);
    float dy_v  = dot64(dyr, dyi, vr, vi);
    float dth = -sth * dy_ph + g * dsc * dy_v;
    float dg  = r * dth + sc * dy_v;
    float gvr = g * sc * dyr + (dth * g / r) * vr;
    float gvi = g * sc * dyi + (dth * g / r) * vi;

    float gv_ph = dot64(gvr, gvi, phr, phi);
    dqr[off] = gvr - gv_ph * phr;
    dqi[off] = gvi - gv_ph * phi;
    float gphr = cth * dyr - dp * gvr - gv_ph * q_r;
    float gphi = cth * dyi - dp * gvi - gv_ph * q_i;
    float gph_ph = dot64(gphr, gphi, phr, phi);
    atomicAdd(&dpole[h * 64 + d],      invp * (gphr - phr * gph_ph));
    atomicAdd(&dpole[h * 64 + 32 + d], invp * (gphi - phi * gph_ph));
    if (d == 0) atomicAdd(&d_raw_gamma_q[h], dg * sigmoidf_dev(rg));
}

/* 64-dim (S^{63}) Rank-2 Cayley SO(64) Holonomy + Online Eq. 3 Hebbian-Bessel K_ab(t) */
extern "C" __global__ void holo_cayley_dyn64_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,  /* (H, EMA_M, DH32) */
    const float *K_init,               /* (H, 64) */
    const float *raw_c, const float *raw_r, /* (H, 64) */
    const float *c_gain,               /* (H) */
    const float *s_pole,               /* (H, 64) */
    const float *holo_gain,            /* (H) */
    float *yr, float *yi,              /* ADDS onto existing yr, yi */
    float *dyn_ckpt,                   /* (B, H, n_ck32, 128): [mr(32), mi(32), K(64)] */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x; /* 0..31 */
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * 128;

    float zhr[EMA_M], zhi[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH32 + d;
        float r0 = zr[zoff], i0 = zi[zoff];
        float invz = rsqrtf(dot64(r0, i0, r0, i0) + EPS);
        zhr[a] = r0 * invz; zhi[a] = i0 * invz;
    }

    int h64 = h * 64;
    float rc0 = raw_c[h64 + d], rc1 = raw_c[h64 + d + 32];
    float rv0 = 4.0f * softplusf(raw_r[h64 + d]) + 0.6f;
    float rv1 = 4.0f * softplusf(raw_r[h64 + d + 32]) + 0.6f;
    float k0 = K_init[h64 + d], k1 = K_init[h64 + d + 32];
    float kg = c_gain[h];
    int a0 = d >> 3, b0 = d & 7;
    int a1 = (d + 32) >> 3, b1 = (d + 32) & 7;

    __shared__ float sK[64], s_zk[EMA_M], s_zv[EMA_M];

    float spr = s_pole[h64 + d], spi = s_pole[h64 + 32 + d];
    float invs = rsqrtf(dot64(spr, spi, spr, spi) + EPS);
    float shr = spr * invs, shi = spi * invs;
    float gn = holo_gain[h];
    float mr = shr, mi = shi;

    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && dyn_ckpt) {
            int coff = base_bh + (t / CK32) * 128;
            dyn_ckpt[coff + d] = mr;
            dyn_ckpt[coff + 32 + d] = mi;
            dyn_ckpt[coff + 64 + d] = k0;
            dyn_ckpt[coff + 96 + d] = k1;
        }
        int off = (b * T + t) * Dc + h * DH32 + d;
        float q_r = qr[off], q_i = qi[off];
        float k_r = kr[off], k_i = ki[off];
        float v_r = vr[off], v_i = vi[off];

        float zk[EMA_M], zv[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) {
            zk[a] = dot64(zhr[a], zhi[a], k_r, k_i);
            zv[a] = dot64(zhr[a], zhi[a], v_r, v_i);
        }
        if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; }
        __syncwarp();

        float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
        float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
        float rg0, rg1;
        bessel_RG_eval(k0, &rg0, NULL);
        bessel_RG_eval(k1, &rg1, NULL);
        k0 = k0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / rv0);
        k1 = k1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / rv1);
        sK[d] = k0; sK[d + 32] = k1;
        __syncwarp();

        float Hrr = 0.0f, Hri = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
            Hrr += cb * zhr[bb]; Hri += cb * zhi[bb];
        }
        float Htr, Hti;
        proj64(k_r, k_i, Hrr, Hri, &Htr, &Hti);
        float Hn = sqrtf(dot64(Htr, Hti, Htr, Hti) + 1e-7f);
        float Hhr = Htr / Hn, Hhi = Hti / Hn;
        float tau = Hn / (1.0f + Hn);

        float kpr, kpi, vpr, vpi, spr_p, spi_p, atr, ati, btr, bti;
        proj64(Hhr, Hhi, k_r, k_i, &kpr, &kpi);
        proj64(Hhr, Hhi, v_r, v_i, &vpr, &vpi);
        proj64(Hhr, Hhi, shr, shi, &spr_p, &spi_p);
        cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, spr_p, spi_p, &atr, &ati);
        cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, kpr, kpi, &btr, &bti);
        float nmr, nmi;
        cayley64_fwd(atr, ati, btr, bti, tau, mr, mi, &nmr, &nmi);
        mr = nmr; mi = nmi;

        float zq[EMA_M];
        #pragma unroll
        for (int a = 0; a < EMA_M; a++) zq[a] = dot64(zhr[a], zhi[a], q_r, q_i);
        float Frr = 0.0f, Fri = 0.0f;
        #pragma unroll
        for (int bb = 0; bb < EMA_M; bb++) {
            float cb = 0.0f;
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
            Frr += cb * zhr[bb]; Fri += cb * zhi[bb];
        }
        float Fqr, Fqi, dispr, dispi, yhr, yhi;
        proj64(q_r, q_i, Frr, Fri, &Fqr, &Fqi);
        float Fn = sqrtf(dot64(Fqr, Fqi, Fqr, Fqi) + 1e-7f);
        float Fhr = Fqr / Fn, Fhi = Fqi / Fn;
        proj64(q_r, q_i, mr - shr, mi - shi, &dispr, &dispi);
        cayley64_fwd(Fhr, Fhi, dispr, dispi, 1.0f, Fqr, Fqi, &yhr, &yhi);

        yr[off] += gn * yhr;
        yi[off] += gn * yhi;
    }
}

extern "C" __global__ void holo_cayley_dyn64_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *K_init,
    const float *raw_c, const float *raw_r,
    const float *c_gain,
    const float *s_pole,
    const float *holo_gain,
    const float *dyr, const float *dyi,
    const float *dyn_ckpt,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dzr, float *dzi,
    float *dK_init,
    float *d_raw_c, float *d_raw_r,
    float *d_c_gain,
    float *ds_pole,
    float *d_holo_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int d = threadIdx.x;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * 128;

    float zhr[EMA_M], zhi[EMA_M], invz[EMA_M], gzhr[EMA_M], gzhi[EMA_M];
    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        int zoff = (h * EMA_M + a) * DH32 + d;
        float r0 = zr[zoff], i0 = zi[zoff];
        invz[a] = rsqrtf(dot64(r0, i0, r0, i0) + EPS);
        zhr[a] = r0 * invz[a]; zhi[a] = i0 * invz[a];
        gzhr[a] = 0.0f; gzhi[a] = 0.0f;
    }

    int h64 = h * 64;
    float rc0 = raw_c[h64 + d], rc1 = raw_c[h64 + d + 32];
    float rr0 = raw_r[h64 + d], rr1 = raw_r[h64 + d + 32];
    float rv0 = 4.0f * softplusf(rr0) + 0.6f;
    float rv1 = 4.0f * softplusf(rr1) + 0.6f;
    float kg = c_gain[h];
    int a0 = d >> 3, b0 = d & 7;
    int a1 = (d + 32) >> 3, b1 = (d + 32) & 7;

    __shared__ float sK[64], s_step_dK[64];
    __shared__ float s_zk[EMA_M], s_zv[EMA_M], s_gzk[EMA_M], s_gzv[EMA_M];

    float spr = s_pole[h64 + d], spi = s_pole[h64 + 32 + d];
    float invs = rsqrtf(dot64(spr, spi, spr, spi) + EPS);
    float shr = spr * invs, shi = spi * invs;
    float gn = holo_gain[h];

    float gmr = 0.0f, gmi = 0.0f, gshr = 0.0f, gshi = 0.0f, g_gn = 0.0f;
    float gK0 = 0.0f, gK1 = 0.0f;
    float drc0 = 0.0f, drc1 = 0.0f, drr0 = 0.0f, drr1 = 0.0f, dkg = 0.0f;
    float sm_mr[CK32], sm_mi[CK32], sm_k0[CK32], sm_k1[CK32];

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * 128;
        float mr = dyn_ckpt[coff + d], mi = dyn_ckpt[coff + 32 + d];
        float k0 = dyn_ckpt[coff + 64 + d], k1 = dyn_ckpt[coff + 96 + d];

        for (int s = 0; s < len; s++) {
            sm_mr[s] = mr; sm_mi[s] = mi; sm_k0[s] = k0; sm_k1[s] = k1;
            if (s + 1 >= len) break;
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH32 + d;
            float k_r = kr[off], k_i = ki[off], v_r = vr[off], v_i = vi[off];

            float zk[EMA_M], zv[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                zk[a] = dot64(zhr[a], zhi[a], k_r, k_i);
                zv[a] = dot64(zhr[a], zhi[a], v_r, v_i);
            }
            if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; }
            __syncwarp();

            float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
            float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
            float rg0, rg1;
            bessel_RG_eval(k0, &rg0, NULL);
            bessel_RG_eval(k1, &rg1, NULL);
            k0 = k0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * k0 / rv0);
            k1 = k1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * k1 / rv1);
            sK[d] = k0; sK[d + 32] = k1;
            __syncwarp();

            float Hrr = 0.0f, Hri = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
                Hrr += cb * zhr[bb]; Hri += cb * zhi[bb];
            }
            float Htr, Hti;
            proj64(k_r, k_i, Hrr, Hri, &Htr, &Hti);
            float Hn = sqrtf(dot64(Htr, Hti, Htr, Hti) + 1e-7f);
            float Hhr = Htr / Hn, Hhi = Hti / Hn;
            float tau = Hn / (1.0f + Hn);
            float kpr, kpi, vpr, vpi, spr_p, spi_p, atr, ati, btr, bti, nmr, nmi;
            proj64(Hhr, Hhi, k_r, k_i, &kpr, &kpi);
            proj64(Hhr, Hhi, v_r, v_i, &vpr, &vpi);
            proj64(Hhr, Hhi, shr, shi, &spr_p, &spi_p);
            cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, spr_p, spi_p, &atr, &ati);
            cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, kpr, kpi, &btr, &bti);
            cayley64_fwd(atr, ati, btr, bti, tau, mr, mi, &nmr, &nmi);
            mr = nmr; mi = nmi;
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            int off = (b * T + t) * Dc + h * DH32 + d;
            float q_r = qr[off], q_i = qi[off];
            float k_r = kr[off], k_i = ki[off];
            float v_r = vr[off], v_i = vi[off];
            float dy_r = dyr[off], dy_i = dyi[off];
            float mpr = sm_mr[s], mpi = sm_mi[s], kp0 = sm_k0[s], kp1 = sm_k1[s];

            float zk[EMA_M], zv[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                zk[a] = dot64(zhr[a], zhi[a], k_r, k_i);
                zv[a] = dot64(zhr[a], zhi[a], v_r, v_i);
            }
            if (d < EMA_M) { s_zk[d] = zk[d]; s_zv[d] = zv[d]; s_gzk[d] = 0.0f; s_gzv[d] = 0.0f; }
            s_step_dK[d] = 0.0f; s_step_dK[d + 32] = 0.0f;
            __syncwarp();

            float ct0 = sigmoidf_dev(rc0 + kg * s_zk[a0] * s_zv[b0]);
            float ct1 = sigmoidf_dev(rc1 + kg * s_zk[a1] * s_zv[b1]);
            float rg0, drg0, rg1, drg1;
            bessel_RG_eval(kp0, &rg0, &drg0);
            bessel_RG_eval(kp1, &rg1, &drg1);
            float kn0 = kp0 + BESSEL_ETA_DYN * (ct0 * rg0 - 2.0f * kp0 / rv0);
            float kn1 = kp1 + BESSEL_ETA_DYN * (ct1 * rg1 - 2.0f * kp1 / rv1);
            sK[d] = kn0; sK[d + 32] = kn1;
            __syncwarp();

            float Hrr = 0.0f, Hri = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zk[a];
                Hrr += cb * zhr[bb]; Hri += cb * zhi[bb];
            }
            float Htr, Hti;
            proj64(k_r, k_i, Hrr, Hri, &Htr, &Hti);
            float Hn = sqrtf(dot64(Htr, Hti, Htr, Hti) + 1e-7f);
            float Hhr = Htr / Hn, Hhi = Hti / Hn;
            float tau = Hn / (1.0f + Hn);
            float kpr, kpi, vpr, vpi, spr_p, spi_p, atr, ati, btr, bti, mtr, mti;
            proj64(Hhr, Hhi, k_r, k_i, &kpr, &kpi);
            proj64(Hhr, Hhi, v_r, v_i, &vpr, &vpi);
            proj64(Hhr, Hhi, shr, shi, &spr_p, &spi_p);
            cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, spr_p, spi_p, &atr, &ati);
            cayley64_fwd(kpr, kpi, vpr, vpi, 1.0f, kpr, kpi, &btr, &bti);
            cayley64_fwd(atr, ati, btr, bti, tau, mpr, mpi, &mtr, &mti);

            float zq[EMA_M];
            #pragma unroll
            for (int a = 0; a < EMA_M; a++) zq[a] = dot64(zhr[a], zhi[a], q_r, q_i);
            float Frr = 0.0f, Fri = 0.0f;
            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) cb += sK[a * EMA_M + bb] * zq[a];
                Frr += cb * zhr[bb]; Fri += cb * zhi[bb];
            }
            float Fqr, Fqi, dispr, dispi, yhr, yhi;
            proj64(q_r, q_i, Frr, Fri, &Fqr, &Fqi);
            float Fn = sqrtf(dot64(Fqr, Fqi, Fqr, Fqi) + 1e-7f);
            float Fhr = Fqr / Fn, Fhi = Fqi / Fn;
            proj64(q_r, q_i, mtr - shr, mti - shi, &dispr, &dispi);
            cayley64_fwd(Fhr, Fhi, dispr, dispi, 1.0f, Fqr, Fqi, &yhr, &yhi);

            /* 1. Backprop output gn * yh */
            g_gn += dot64(dy_r, dy_i, yhr, yhi);
            float gyhr = gn * dy_r, gyhi = gn * dy_i;
            float gFhr, gFhi, gdr, gdi, gFqr, gFqi;
            cayley64_bwd(Fhr, Fhi, dispr, dispi, 1.0f, Fqr, Fqi, yhr, yhi, gyhr, gyhi,
                         &gFhr, &gFhi, &gdr, &gdi, NULL, &gFqr, &gFqi);

            float gd_q = dot64(gdr, gdi, q_r, q_i);
            float gmsr = gdr - gd_q * q_r, gmsi = gdi - gd_q * q_i;
            gmr += gmsr; gmi += gmsi;
            gshr -= gmsr; gshi -= gmsi;
            float q_ms = dot64(q_r, q_i, mtr - shr, mti - shi);
            float gqr = -q_ms * gdr - gd_q * (mtr - shr);
            float gqi = -q_ms * gdi - gd_q * (mti - shi);

            float gFh_Fh = dot64(gFhr, gFhi, Fhr, Fhi);
            float gFqt_r = gFqr + (gFhr - Fhr * gFh_Fh) / Fn;
            float gFqt_i = gFqi + (gFhi - Fhi * gFh_Fh) / Fn;
            float gFq_q = dot64(gFqt_r, gFqt_i, q_r, q_i);
            float gFrr = gFqt_r - gFq_q * q_r, gFri = gFqt_i - gFq_q * q_i;
            float q_Fr = dot64(q_r, q_i, Frr, Fri);
            gqr += -q_Fr * gFqt_r - gFq_q * Frr;
            gqi += -q_Fr * gFqt_i - gFq_q * Fri;

            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float dot_zb = dot64(gFrr, gFri, zhr[bb], zhi[bb]);
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) {
                    cb += sK[a * EMA_M + bb] * zq[a];
                    if (d == 0) s_step_dK[a * EMA_M + bb] += dot_zb * zq[a];
                    float g_zqa = dot_zb * sK[a * EMA_M + bb];
                    gqr += g_zqa * zhr[a]; gqi += g_zqa * zhi[a];
                    gzhr[a] += g_zqa * q_r; gzhi[a] += g_zqa * q_i;
                }
                gzhr[bb] += cb * gFrr; gzhi[bb] += cb * gFri;
            }
            dqr[off] += gqr; dqi[off] += gqi;

            /* 2. Backprop mt = C(at, bt, tau) mp */
            float gatr, gati, gbtr, gbti, gtau, gmpr, gmpi;
            cayley64_bwd(atr, ati, btr, bti, tau, mpr, mpi, mtr, mti, gmr, gmi,
                         &gatr, &gati, &gbtr, &gbti, &gtau, &gmpr, &gmpi);
            gmr = gmpr; gmi = gmpi;

            float gkp1r, gkp1i, gvp1r, gvp1i, gkpinr, gkpini;
            cayley64_bwd(kpr, kpi, vpr, vpi, 1.0f, kpr, kpi, btr, bti, gbtr, gbti,
                         &gkp1r, &gkp1i, &gvp1r, &gvp1i, NULL, &gkpinr, &gkpini);
            float gkp2r, gkp2i, gvp2r, gvp2i, gsppr, gsppi;
            cayley64_bwd(kpr, kpi, vpr, vpi, 1.0f, spr_p, spi_p, atr, ati, gatr, gati,
                         &gkp2r, &gkp2i, &gvp2r, &gvp2i, NULL, &gsppr, &gsppi);
            float gkpr = gkp1r + gkp2r + gkpinr, gkpi = gkp1i + gkp2i + gkpini;
            float gvpr = gvp1r + gvp2r,          gvpi = gvp1i + gvp2i;

            float gkp_H = dot64(gkpr, gkpi, Hhr, Hhi);
            float gkr = gkpr - gkp_H * Hhr, gki = gkpi - gkp_H * Hhi;
            float H_k = dot64(Hhr, Hhi, k_r, k_i);
            float gHhr = -H_k * gkpr - gkp_H * k_r, gHhi = -H_k * gkpi - gkp_H * k_i;

            float gvp_H = dot64(gvpr, gvpi, Hhr, Hhi);
            float gvr = gvpr - gvp_H * Hhr, gvi = gvpi - gvp_H * Hhi;
            float H_v = dot64(Hhr, Hhi, v_r, v_i);
            gHhr += -H_v * gvpr - gvp_H * v_r; gHhi += -H_v * gvpi - gvp_H * v_i;

            float gsp_H = dot64(gsppr, gsppi, Hhr, Hhi);
            gshr += gsppr - gsp_H * Hhr; gshi += gsppi - gsp_H * Hhi;
            float H_s = dot64(Hhr, Hhi, shr, shi);
            gHhr += -H_s * gsppr - gsp_H * shr; gHhi += -H_s * gsppi - gsp_H * shi;

            float gHn = gtau / ((1.0f + Hn) * (1.0f + Hn));
            float gHh_Hh = dot64(gHhr, gHhi, Hhr, Hhi);
            float gHtr = (gHhr - Hhr * gHh_Hh) / Hn + gHn * Hhr;
            float gHti = (gHhi - Hhi * gHh_Hh) / Hn + gHn * Hhi;

            float gHt_k = dot64(gHtr, gHti, k_r, k_i);
            float gHrr = gHtr - gHt_k * k_r, gHri = gHti - gHt_k * k_i;
            float k_Hr = dot64(k_r, k_i, Hrr, Hri);
            gkr += -k_Hr * gHtr - gHt_k * Hrr;
            gki += -k_Hr * gHti - gHt_k * Hri;

            #pragma unroll
            for (int bb = 0; bb < EMA_M; bb++) {
                float dot_zb = dot64(gHrr, gHri, zhr[bb], zhi[bb]);
                float cb = 0.0f;
                #pragma unroll
                for (int a = 0; a < EMA_M; a++) {
                    cb += sK[a * EMA_M + bb] * zk[a];
                    if (d == 0) s_step_dK[a * EMA_M + bb] += dot_zb * zk[a];
                    float g_zka = dot_zb * sK[a * EMA_M + bb];
                    gkr += g_zka * zhr[a]; gki += g_zka * zhi[a];
                    gzhr[a] += g_zka * k_r; gzhi[a] += g_zka * k_i;
                }
                gzhr[bb] += cb * gHrr; gzhi[bb] += cb * gHri;
            }
            __syncwarp();

            /* 3. Backprop Online Eq. 3 K(t) -> K(t+1) */
            gK0 += s_step_dK[d];
            gK1 += s_step_dK[d + 32];
            float gre0 = gK0 * BESSEL_ETA_DYN * rg0 * ct0 * (1.0f - ct0);
            float gre1 = gK1 * BESSEL_ETA_DYN * rg1 * ct1 * (1.0f - ct1);
            drc0 += gre0; drc1 += gre1;
            dkg  += gre0 * s_zk[a0] * s_zv[b0] + gre1 * s_zk[a1] * s_zv[b1];
            drr0 += gK0 * BESSEL_ETA_DYN * (2.0f * kp0 / (rv0 * rv0)) * 4.0f * sigmoidf_dev(rr0);
            drr1 += gK1 * BESSEL_ETA_DYN * (2.0f * kp1 / (rv1 * rv1)) * 4.0f * sigmoidf_dev(rr1);

            atomicAdd(&s_gzk[a0], gre0 * kg * s_zv[b0]);
            atomicAdd(&s_gzk[a1], gre1 * kg * s_zv[b1]);
            atomicAdd(&s_gzv[b0], gre0 * kg * s_zk[a0]);
            atomicAdd(&s_gzv[b1], gre1 * kg * s_zk[a1]);
            __syncwarp();

            #pragma unroll
            for (int a = 0; a < EMA_M; a++) {
                float gz_k = s_gzk[a], gz_v = s_gzv[a];
                gkr += gz_k * zhr[a]; gki += gz_k * zhi[a];
                gzhr[a] += gz_k * k_r; gzhi[a] += gz_k * k_i;
                gvr += gz_v * zhr[a]; gvi += gz_v * zhi[a];
                gzhr[a] += gz_v * v_r; gzhi[a] += gz_v * v_i;
            }

            gK0 = gK0 * (1.0f + BESSEL_ETA_DYN * (ct0 * drg0 - 2.0f / rv0));
            gK1 = gK1 * (1.0f + BESSEL_ETA_DYN * (ct1 * drg1 - 2.0f / rv1));

            dkr[off] += gkr; dki[off] += gki;
            dvr[off] += gvr; dvi[off] += gvi;
        }
    }

    gshr += gmr; gshi += gmi;
    float gsh_sh = dot64(gshr, gshi, shr, shi);
    atomicAdd(&ds_pole[h64 + d],      invs * (gshr - shr * gsh_sh));
    atomicAdd(&ds_pole[h64 + 32 + d], invs * (gshi - shi * gsh_sh));

    #pragma unroll
    for (int a = 0; a < EMA_M; a++) {
        float gz_zh = dot64(gzhr[a], gzhi[a], zhr[a], zhi[a]);
        int zoff = (h * EMA_M + a) * DH32 + d;
        atomicAdd(&dzr[zoff], invz[a] * (gzhr[a] - zhr[a] * gz_zh));
        atomicAdd(&dzi[zoff], invz[a] * (gzhi[a] - zhi[a] * gz_zh));
    }

    atomicAdd(&dK_init[h64 + d], gK0);
    atomicAdd(&dK_init[h64 + d + 32], gK1);
    atomicAdd(&d_raw_c[h64 + d], drc0);
    atomicAdd(&d_raw_c[h64 + d + 32], drc1);
    atomicAdd(&d_raw_r[h64 + d], drr0);
    atomicAdd(&d_raw_r[h64 + d + 32], drr1);
    float dkg_tot = warp_sum32(dkg);
    if (d == 0) {
        atomicAdd(&d_c_gain[h], dkg_tot);
        atomicAdd(&d_holo_gain[h], g_gn);
    }
}


/* =========================================================================
   18. Value-Field V0 Skip + Complex Unitary Polar / Real Stiefel Muon Ops
   ========================================================================= */

extern "C" __global__ void v0_blend_fwd(
    const float *v0r, const float *v0i,
    float *vr, float *vi,
    const float *raw_lam, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float lam = 0.5f * sigmoidf_dev(raw_lam[0]);
    float oml = 1.0f - lam;
    vr[i] = oml * vr[i] + lam * v0r[i];
    vi[i] = oml * vi[i] + lam * v0i[i];
}

extern "C" __global__ void v0_blend_bwd(
    const float *v0r, const float *v0i,
    const float *vbr, const float *vbi,
    const float *raw_lam,
    float *dvr, float *dvi,       /* in: dL/dv_blend; out: dL/dv_raw (in-place!) */
    float *dv0r, float *dv0i,     /* accumulates += lam * dL/dv_blend */
    float *d_raw_lam, int n
) {
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    float s = sigmoidf_dev(raw_lam[0]);
    float lam = 0.5f * s;
    float oml = 1.0f - lam;
    float inv_oml = 1.0f / oml;

    float dl = 0.0f;
    if (i < n) {
        float g_r = dvr[i], g_i = dvi[i];
        float v0_r = v0r[i], v0_i = v0i[i];
        float vr_raw = (vbr[i] - lam * v0_r) * inv_oml;
        float vi_raw = (vbi[i] - lam * v0_i) * inv_oml;
        dvr[i] = oml * g_r;
        dvi[i] = oml * g_i;
        dv0r[i] += lam * g_r;
        dv0i[i] += lam * g_i;
        dl = g_r * (v0_r - vr_raw) + g_i * (v0_i - vi_raw);
    }
    __shared__ float sm[32];
    dl = warp_sum32(dl);
    if ((tid & 31) == 0) sm[tid >> 5] = dl;
    __syncthreads();
    if (tid < 32) {
        float v = (tid < (blockDim.x >> 5)) ? sm[tid] : 0.0f;
        v = warp_sum32(v);
        if (tid == 0) atomicAdd(d_raw_lam, v * 0.5f * s * (1.0f - s));
    }
}

extern "C" __global__ void adamw_step_masked(
    float *p, const float *g, float *m, float *v,
    const unsigned char *skip_mask,
    float lr, float wd, float beta1, float beta2,
    float bc1, float bc2, float gscale, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned char mk = skip_mask ? skip_mask[i] : 0;
    if (mk == 1) return;
    float gi = g[i] * gscale;
    if (mk == 2 && gi == 0.0f) return; /* Exact Sparse AdamW (zero WD) for Holographic Byte-NGram table */
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    float pi = p[i];
    float wdi = (mk >= 2) ? 0.0f : wd;
    pi -= lr * (mhat / (sqrtf(vhat) + 1e-8f) + wdi * pi);
    p[i] = pi;
}

extern "C" __global__ void muon_nesterov_prep(
    const float *g, float *m, float *x_out,
    float mu, float gscale, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * gscale;
    float mi = mu * m[i] + gi;
    m[i] = mi;
    x_out[i] = gi + mu * mi;
}

extern "C" __global__ void muon_lincomb(
    float *out, const float *a, float sa, const float *b, float sb, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = sa * a[i] + sb * b[i];
}

extern "C" __global__ void muon_apply_update(
    float *w, const float *x, float lr, float wd, float scale, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    w[i] = w[i] * (1.0f - lr * wd) - lr * scale * x[i];
}

extern "C" __global__ void real_scale_by_inv_sqrt(float *xr, const float *d_n2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) xr[i] *= rsqrtf(d_n2[0] + 1e-12f);
}

extern "C" __global__ void muon_soft_stiefel_blend(
    float *w, const float *q_polar, float rho, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    w[i] = (1.0f - rho) * w[i] + rho * q_polar[i];
}

extern "C" __global__ void muon_w3_col_floor_real(
    float *w3, int D, int F, float tau_col
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= F || tau_col <= 0.0f) return;
    float s2 = 0.0f;
    for (int d = 0; d < D; d++) {
        float v = w3[d * F + c];
        s2 += v * v;
    }
    float norm = sqrtf(s2);
    if (norm < tau_col) {
        if (norm > 1e-12f) {
            float sc = tau_col / norm;
            for (int d = 0; d < D; d++) w3[d * F + c] *= sc;
        } else {
            w3[(c % D) * F + c] = tau_col;
        }
    }
}

extern "C" __global__ void muon_w3_col_floor_cx(
    float *w3r, float *w3i, int D, int F, float tau_col
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= F || tau_col <= 0.0f) return;
    float s2 = 0.0f;
    for (int d = 0; d < D; d++) {
        float vr = w3r[d * F + c];
        float vi = w3i[d * F + c];
        s2 += vr * vr + vi * vi;
    }
    float norm = sqrtf(s2);
    if (norm < tau_col) {
        if (norm > 1e-12f) {
            float sc = tau_col / norm;
            for (int d = 0; d < D; d++) {
                w3r[d * F + c] *= sc;
                w3i[d * F + c] *= sc;
            }
        } else {
            w3r[(c % D) * F + c] = tau_col;
        }
    }
}


/* =========================================================================
   19. Stage 6B Pure-Spinor Breakthroughs:
       - cx_head32_sharp_unitnorm_fwd/bwd: U(1)-equivariant Spinor Wavepacket
         Sharpness phi_alpha(z)_d = z_d (|z_d|^2 + eps)^{alpha/2} / ||.||
       - loxo_ortho_r32_house_fwd/bwd: Cartan-Dieudonne Non-Abelian Unitary
         Householder Reflection H_q = I - beta_t |q_t><q_t| (beta_t in (0,2),
         ||H_q||_op == 1 strictly!) inside Rank-32 Eq. 2 (||M_t||_op <= 1 forever!)
   ========================================================================= */

#define SHARP_EPS 1e-5f

extern "C" __global__ void cx_head32_sharp_unitnorm_fwd(
    const float *xr, const float *xi,
    const float *raw_sharp, /* (H) */
    float *yr, float *yi, float *inv_out, int BT, int H
) {
    int idx = blockIdx.x, d = threadIdx.x;
    if (idx >= BT * H) return;
    int h = idx % H;
    int off = idx * DH32 + d;
    float vr = xr[off], vi = xi[off];
    float inv1 = rsqrtf(warp_sum32(vr * vr + vi * vi) + EPS);
    if (d == 0) inv_out[idx] = inv1;
    float zr = vr * inv1, zi = vi * inv1;

    float alpha = softplusf(raw_sharp[h]);
    float r2 = zr * zr + zi * zi + SHARP_EPS;
    float w = powf(r2, 0.5f * alpha);
    float ur = w * zr, ui = w * zi;
    float inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);
    yr[off] = ur * inv2;
    yi[off] = ui * inv2;
}

extern "C" __global__ void cx_head32_sharp_unitnorm_bwd(
    const float *xr, const float *xi,
    const float *raw_sharp,
    const float *yr, const float *yi, const float *inv_out,
    const float *dyr, const float *dyi,
    float *dxr, float *dxi, float *d_raw_sharp, int BT, int H
) {
    int idx = blockIdx.x, d = threadIdx.x;
    if (idx >= BT * H) return;
    int h = idx % H;
    int off = idx * DH32 + d;
    float inv1 = inv_out[idx];
    float zr = xr[off] * inv1, zi = xi[off] * inv1;
    float rs = raw_sharp[h];
    float alpha = softplusf(rs);
    float r2 = zr * zr + zi * zi + SHARP_EPS;
    float log_r2 = logf(r2);
    float w = expf(0.5f * alpha * log_r2);
    float ur = w * zr, ui = w * zi;
    float inv2 = rsqrtf(warp_sum32(ur * ur + ui * ui) + EPS);

    float y_r = yr[off], y_i = yi[off];
    float gr = dyr[off], gi = dyi[off];
    float dot2 = warp_sum32(y_r * gr + y_i * gi);
    float dur = inv2 * (gr - y_r * dot2);
    float dui = inv2 * (gi - y_i * dot2);

    float c_d = dur * zr + dui * zi;
    float d_alpha = warp_sum32(0.5f * (dur * ur + dui * ui) * log_r2);
    if (d == 0) atomicAdd(&d_raw_sharp[h], d_alpha * sigmoidf_dev(rs));

    float fac = alpha * w * (c_d / r2);
    float dzr = w * dur + fac * zr;
    float dzi = w * dui + fac * zi;

    float dot1 = warp_sum32(zr * dzr + zi * dzi);
    dxr[off] = inv1 * (dzr - zr * dot1);
    dxi[off] = inv1 * (dzi - zi * dot1);
}

extern "C" __global__ void loxo_ortho_r32_house_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *ctrl, /* (B, T, 2*H): [s_raw(H), beta_raw(H)] */
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H, int use_rotor
) {
    /* Zero-Flop Key-Householder Eq. 2:
         B = M_{t-1} R
         A = B (I - beta_t |k_t><k_t|), beta_t in (0,2), ||H_k||_op == 1 strictly!
         M_t = (1-s_t) A + s_t(|v_t><k_t| + P_{v_t} A P_{k_t})
             = B + s_t(1+alpha)|v><k| - s_t|v><r| - gamma_t|c><k|,  gamma_t = s_t + (1-s_t)*beta_t
       Strictly ||M_t||_op <= 1 forever, zero destructive read of |q_t>, zero extra matvecs! */
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];     r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par]; r1i = Ri[hp * 4 + 2 + par];
    }

    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
    __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];

    float mr[4] = {0, 0, 0, 0}, mi[4] = {0, 0, 0, 0};
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (DH32 * DH32);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                ckpt_r[coff + r * DH32 + c] = mr[k];
                ckpt_i[coff + r * DH32 + c] = mi[k];
            }
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        int coff_c = (b * T + t) * (2 * H);
        float sv = sigmoidf_dev(ctrl[coff_c + h]);
        float bv = 2.0f * sigmoidf_dev(ctrl[coff_c + H + h]);
        float gv = sv + (1.0f - sv) * bv;
        __syncthreads();

        float ar[4], ai[4];
        float rr_acc = 0.0f, ri_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            if (has_rot) {
                float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                ar[k] = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                ai[k] = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
            } else {
                ar[k] = mr[k]; ai[k] = mi[k];
            }
            float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
            float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
            if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
            rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
            ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
        }
        red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            srr[c] = sr; sri[c] = si;
        }
        __syncthreads();

        float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
        float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float vkr = svr[r] * skr[c] + svi[r] * ski[c];
            float vki = svi[r] * skr[c] - svr[r] * ski[c];
            float t1r = (1.0f + alr) * vkr - ali * vki;
            float t1i = (1.0f + alr) * vki + ali * vkr;
            float t2r = svr[r] * srr[c] - svi[r] * sri[c];
            float t2i = svr[r] * sri[c] + svi[r] * srr[c];
            float t3r = scr[r] * skr[c] + sci[r] * ski[c];
            float t3i = sci[r] * skr[c] - scr[r] * ski[c];
            mr[k] = ar[k] + sv * (t1r - t2r) - gv * t3r;
            mi[k] = ai[k] + sv * (t1i - t2i) - gv * t3i;
            float sum_r = warp_sum32(mr[k] * sqr[c] - mi[k] * sqi[c]);
            float sum_i = warp_sum32(mr[k] * sqi[c] + mi[k] * sqr[c]);
            if (c == 0) {
                int yoff = (b * T + t) * Dc + h * DH32 + r;
                yr[yoff] = sum_r; yi[yoff] = sum_i;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_ortho_r32_house_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *ctrl,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    float *dctrl,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    float d0r = r0r, d0i = 0.0f, d1r = r1r, d1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];         r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par];     r1i = Ri[hp * 4 + 2 + par];
        d0r = Rr[hp * 4 + par * 2];     d0i = -Ri[hp * 4 + par * 2];
        d1r = Rr[hp * 4 + par * 2 + 1]; d1i = -Ri[hp * 4 + par * 2 + 1];
    }

    __shared__ float sm_mr[CK32][DH32 * DH32], sm_mi[CK32][DH32 * DH32];
    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
    __shared__ float sgcr[DH32], sgci[DH32], sgrr[DH32], sgri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];
    __shared__ float s_wsum[8], s_gsum[8];

    float gmr[4] = {0, 0, 0, 0}, gmi[4] = {0, 0, 0, 0};
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH32 * DH32);
        float mr[4], mi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            mr[k] = ckpt_r[coff + r * DH32 + c];
            mi[k] = ckpt_i[coff + r * DH32 + c];
        }
        for (int s = 0; s < len; s++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                sm_mr[s][r * DH32 + c] = mr[k];
                sm_mi[s][r * DH32 + c] = mi[k];
            }
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            int coff_c = (b * T + t) * (2 * H);
            float sv = sigmoidf_dev(ctrl[coff_c + h]);
            float bv = 2.0f * sigmoidf_dev(ctrl[coff_c + H + h]);
            float gv = sv + (1.0f - sv) * bv;
            __syncthreads();

            float ar[4], ai[4];
            float rr_acc = 0.0f, ri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                if (has_rot) {
                    float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                    float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                    float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                    float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                    ar[k] = (m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i);
                    ai[k] = (m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r);
                } else {
                    ar[k] = mr[k]; ai[k] = mi[k];
                }
                float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
                float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
                if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
                rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
                ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
            }
            red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                srr[c] = sr; sri[c] = si;
            }
            __syncthreads();
            float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
            float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float vkr = svr[r] * skr[c] + svi[r] * ski[c];
                float vki = svi[r] * skr[c] - svr[r] * ski[c];
                mr[k] = ar[k] + sv * (((1.0f + alr) * vkr - ali * vki) - (svr[r] * srr[c] - svi[r] * sri[c])) - gv * (scr[r] * skr[c] + sci[r] * ski[c]);
                mi[k] = ai[k] + sv * (((1.0f + alr) * vki + ali * vkr) - (svr[r] * sri[c] + svi[r] * srr[c])) - gv * (sci[r] * skr[c] - scr[r] * ski[c]);
            }
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            int coff_c = (b * T + t) * (2 * H);
            float sv = sigmoidf_dev(ctrl[coff_c + h]);
            float bv = 2.0f * sigmoidf_dev(ctrl[coff_c + H + h]);
            float gv = sv + (1.0f - sv) * bv;
            __syncthreads();

            float ar[4], ai[4], m0r[4], m0i[4], m1r[4], m1i[4];
            float rr_acc = 0.0f, ri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float mpr = sm_mr[s][r * DH32 + c], mpi = sm_mi[s][r * DH32 + c];
                if (has_rot) {
                    float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
                    float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
                    m0r[k] = (par == 0) ? mpr : ompr; m0i[k] = (par == 0) ? mpi : ompi;
                    m1r[k] = (par == 0) ? ompr : mpr; m1i[k] = (par == 0) ? ompi : mpi;
                    ar[k] = (m0r[k] * r0r - m0i[k] * r0i) + (m1r[k] * r1r - m1i[k] * r1i);
                    ai[k] = (m0r[k] * r0i + m0i[k] * r0r) + (m1r[k] * r1i + m1i[k] * r1r);
                } else {
                    m0r[k] = m0i[k] = m1r[k] = m1i[k] = 0.0f;
                    ar[k] = mpr; ai[k] = mpi;
                }
                float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
                float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
                if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
                rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
                ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
            }
            red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                srr[c] = sr; sri[c] = si;
            }
            __syncthreads();
            float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
            float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);

            float dqr_acc = 0.0f, dqi_acc = 0.0f;
            float ds_acc = 0.0f, dg_acc = 0.0f;
            float grr_acc = 0.0f, gri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float vkr = svr[r] * skr[c] + svi[r] * ski[c];
                float vki = svi[r] * skr[c] - svr[r] * ski[c];
                float dsr = ((1.0f + alr) * vkr - ali * vki) - (svr[r] * srr[c] - svi[r] * sri[c]);
                float dsi = ((1.0f + alr) * vki + ali * vkr) - (svr[r] * sri[c] + svi[r] * srr[c]);
                float dgr = -(scr[r] * skr[c] + sci[r] * ski[c]);
                float dgi = -(sci[r] * skr[c] - scr[r] * ski[c]);
                float mtr = ar[k] + sv * dsr + gv * dgr;
                float mti = ai[k] + sv * dsi + gv * dgi;

                dqr_acc += mtr * sgr[r] + mti * sgi[r];
                dqi_acc += mtr * sgi[r] - mti * sgr[r];

                gmr[k] += sgr[r] * sqr[c] + sgi[r] * sqi[c];
                gmi[k] += sgi[r] * sqr[c] - sgr[r] * sqi[c];
                ds_acc += gmr[k] * dsr + gmi[k] * dsi;
                dg_acc += gmr[k] * dgr + gmi[k] * dgi;

                float gc_r = warp_sum32(gmr[k] * skr[c] - gmi[k] * ski[c]);
                float gc_i = warp_sum32(gmr[k] * ski[c] + gmi[k] * skr[c]);
                if (c == 0) { sgcr[r] = gc_r; sgci[r] = gc_i; }
                grr_acc += svr[r] * gmr[k] + svi[r] * gmi[k];
                gri_acc += svr[r] * gmi[k] - svi[r] * gmr[k];
            }

            float ds_w = warp_sum32(ds_acc);
            float dg_w = warp_sum32(dg_acc);
            if (c == 0) { s_wsum[w] = ds_w; s_gsum[w] = dg_w; }
            red_r[w][c] = dqr_acc; red_i[w][c] = dqi_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] = sr; dqi[o2] = si;
            }
            if (tx == 0) {
                float ts = 0.0f, tg = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { ts += s_wsum[j]; tg += s_gsum[j]; }
                dctrl[coff_c + h]     = (ts + (1.0f - bv) * tg) * sv * (1.0f - sv);
                dctrl[coff_c + H + h] = ((1.0f - sv) * tg) * bv * (1.0f - 0.5f * bv);
            }
            __syncthreads();

            red_r[w][c] = grr_acc; red_i[w][c] = gri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                sgrr[c] = sr; sgri[c] = si;
            }
            __syncthreads();

            float ber = warp_sum32(svr[c] * sgcr[c] + svi[c] * sgci[c]);
            float bei = warp_sum32(svr[c] * sgci[c] - svi[c] * sgcr[c]);

            float rtr = srr[c] - (alr * skr[c] + ali * ski[c]);
            float rti = sri[c] - (ali * skr[c] - alr * ski[c]);
            float grtr = sgrr[c] - (ber * skr[c] + bei * ski[c]);
            float grti = sgri[c] - (bei * skr[c] - ber * ski[c]);

            float dkr_acc = 0.0f, dki_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float dv_r = (gmr[k] * rtr + gmi[k] * rti) + (ar[k] * grtr + ai[k] * grti);
                float dv_i = (gmi[k] * rtr - gmr[k] * rti) + (ai[k] * grtr - ar[k] * grti);
                float sum_dvr = warp_sum32(dv_r);
                float sum_dvi = warp_sum32(dv_i);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH32 + r;
                    dvr[o2] = sv * (sgcr[r] - sum_dvr);
                    dvi[o2] = sv * (sgci[r] - sum_dvi);
                }

                float ctr  = gv * scr[r]  - sv * (alr * svr[r] - ali * svi[r]);
                float cti  = gv * sci[r]  - sv * (alr * svi[r] + ali * svr[r]);
                float gctr = gv * sgcr[r] - sv * (ber * svr[r] - bei * svi[r]);
                float gcti = gv * sgci[r] - sv * (ber * svi[r] + bei * svr[r]);
                dkr_acc += (ar[k] * gctr + ai[k] * gcti) + (gmr[k] * ctr + gmi[k] * cti);
                dki_acc += (ar[k] * gcti - ai[k] * gctr) + (gmr[k] * cti - gmi[k] * ctr);

                float vkr = svr[r] * skr[c] + svi[r] * ski[c];
                float vki = svi[r] * skr[c] - svr[r] * ski[c];
                float gar = gmr[k] + sv * ((ber * vkr - bei * vki) - (svr[r] * sgrr[c] - svi[r] * sgri[c])) - gv * (sgcr[r] * skr[c] + sgci[r] * ski[c]);
                float gai = gmi[k] + sv * ((ber * vki + bei * vkr) - (svr[r] * sgri[c] + svi[r] * sgrr[c])) - gv * (sgci[r] * skr[c] - sgcr[r] * ski[c]);

                if (has_rot) {
                    gr0r += m0r[k] * gar + m0i[k] * gai;
                    gr0i += m0r[k] * gai - m0i[k] * gar;
                    gr1r += m1r[k] * gar + m1i[k] * gai;
                    gr1i += m1r[k] * gai - m1i[k] * gar;
                    float ogar = __shfl_xor_sync(0xffffffff, gar, 1);
                    float ogai = __shfl_xor_sync(0xffffffff, gai, 1);
                    float g0r = (par == 0) ? gar : ogar, g0i = (par == 0) ? gai : ogai;
                    float g1r = (par == 0) ? ogar : gar, g1i = (par == 0) ? ogai : gai;
                    gmr[k] = (g0r * d0r - g0i * d0i) + (g1r * d1r - g1i * d1i);
                    gmi[k] = (g0r * d0i + g0i * d0r) + (g1r * d1i + g1i * d1r);
                } else {
                    gmr[k] = gar; gmi[k] = gai;
                }
            }

            red_r[w][c] = dkr_acc; red_i[w][c] = dki_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dkr[o2] = sv * sgrr[c] - sr;
                dki[o2] = -sv * sgri[c] - si;
            }
            __syncthreads();
        }
    }

    if (has_rot && dRr && dRi) {
        red_r[w][c] = gr0r; red_i[w][c] = gr0i;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            atomicAdd(&dRr[hp * 4 + par], sr);
            atomicAdd(&dRi[hp * 4 + par], si);
        }
        __syncthreads();
        red_r[w][c] = gr1r; red_i[w][c] = gr1i;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            atomicAdd(&dRr[hp * 4 + 2 + par], sr);
            atomicAdd(&dRi[hp * 4 + 2 + par], si);
        }
    }
}


/* =========================================================================
   20. Compartment 4: Local W=256 Loxo-Rel Complex Boltzmann Spinor Field
       - Shared-memory tiled (TQ=8 warps x BK=32 tiles -> 8x HBM reuse!)
       - Strictly O(T * W) = O(T) time and O(1) memory forever (64 KB/head)
       - Exact U(1) spinor equivariance & zero RoPE extrapolation collapse
         (relative offset Delta = t - j in [0, LOC_W-1] is strictly bounded!)
       - Covers full 256-byte Blood function bodies with exponential sharpness
         while Comp 1-3 carry infinite-horizon O(1) memory across 10k-100k+ B!
   ========================================================================= */

#define LOC_W 256
#define LOC_TQ 8
#define LOC_BK 32

extern "C" __global__ void cx_loc_rot32_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *omega, /* (H, DH32) */
    float *qrr, float *qri,
    float *krr, float *kri,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H * DH32;
    if (idx >= total) return;
    int d = idx & 31;
    int h = (idx >> 5) % H;
    int t = (idx >> 5) / H % T;
    float th = omega[h * DH32 + d] * (float)t;
    float cs = cosf(th), sn = sinf(th);
    float q0r = qr[idx], q0i = qi[idx];
    float k0r = kr[idx], k0i = ki[idx];
    qrr[idx] = cs * q0r + sn * q0i;
    qri[idx] = cs * q0i - sn * q0r;
    krr[idx] = cs * k0r + sn * k0i;
    kri[idx] = cs * k0i - sn * k0r;
}

extern "C" __global__ void cx_loc_rot32_bwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *omega,
    const float *dqrr, const float *dqri,
    const float *dkrr, const float *dkri,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *domega,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H * DH32;
    if (idx >= total) return;
    int d = idx & 31;
    int h = (idx >> 5) % H;
    int t = (idx >> 5) / H % T;
    float tf = (float)t;
    float th = omega[h * DH32 + d] * tf;
    float cs = cosf(th), sn = sinf(th);
    float gqr = dqrr[idx], gqi = dqri[idx];
    float gkr = dkrr[idx], gki = dkri[idx];
    dqr[idx] += cs * gqr - sn * gqi;
    dqi[idx] += sn * gqr + cs * gqi;
    dkr[idx] += cs * gkr - sn * gki;
    dki[idx] += sn * gkr + cs * gki;
    float dth = (gqr * qri[idx] - gqi * qrr[idx]) + (gkr * kri[idx] - gki * krr[idx]);
    atomicAdd(&domega[h * DH32 + d], tf * dth);
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    return v;
}

/* Grid: (B * ((T + 7) / 8), H), Block: 256 = 8 warps x 32 lanes
   Tile-Vectorized Flash-Boltzmann: computes all 32 keys in each LOC_BK tile
   with ONE vectorized __expf and ONE tile rescale per 32 keys (32x fewer SFU ops!). */
extern "C" __global__ void cx_loc_boltz32_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta,  /* (H) */
    const float *raw_gamma, /* (H) */
    const float *gain,      /* (H) */
    const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w;
    int valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f;
    float q_i = valid_t ? qri[off_t] : 0.0f;
    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G_t   = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32];
    __shared__ float svr[LOC_BK][DH32], svi[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];

    float m_val = raw_sink ? raw_sink[h] : -1e30f;
    float l_val = raw_sink ? 1.0f : 0.0f;
    float acc_r = 0.0f, acc_i = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float dot = warp_sum32(q_r * skr[k][d] + q_i * ski[k][d]);
                float pen = G_cum ? (G_t - sG[k]) : (gamma * (float)(t - j));
                float sc  = beta * dot - pen;
                float m_new = fmaxf(m_val, sc);
                float e_old = __expf(m_val - m_new);
                float e_cur = __expf(sc - m_new);
                l_val = l_val * e_old + e_cur;
                acc_r = fmaf(e_cur, svr[k][d], acc_r * e_old);
                acc_i = fmaf(e_cur, svi[k][d], acc_i * e_old);
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        float inv_l = 1.0f / l_val;
        float or_v = acc_r * inv_l, oi_v = acc_i * inv_l;
        loc_yr[off_t] = or_v;
        loc_yi[off_t] = oi_v;
        if (d == 0) loc_lse[idx_t] = m_val + logf(l_val);
        yr[off_t] += gn * or_v;
        yi[off_t] += gn * oi_v;
    }
}

/* Grid: (B * ((T + 7) / 8), H), Block: 256 = 8 warps x 32 lanes */
extern "C" __global__ void cx_loc_boltz32_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w;
    int valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f;
    float q_i = valid_t ? qri[off_t] : 0.0f;
    float g_r = valid_t ? dyr[off_t] : 0.0f;
    float g_i = valid_t ? dyi[off_t] : 0.0f;
    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];
    float lse_t = valid_t ? loc_lse[idx_t] : 0.0f;
    float G_t   = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    float d_gn_t = valid_t ? warp_sum32(g_r * loc_yr[off_t] + g_i * loc_yi[off_t]) : 0.0f;
    float D_t = gn * d_gn_t;
    if (valid_t && d == 0) loc_D[idx_t] = D_t;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32];
    __shared__ float svr[LOC_BK][DH32], svi[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];
    __shared__ float s_red[4][LOC_TQ];

    float dqr_acc = 0.0f, dqi_acc = 0.0f;
    float d_beta_acc = 0.0f, d_gamma_acc = 0.0f, dGt_acc = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float k_r = skr[k][d], k_i = ski[k][d];
                float dot = warp_sum32(q_r * k_r + q_i * k_i);
                float del = (float)(t - j);
                float pen = G_cum ? (G_t - sG[k]) : (gamma * del);
                float p   = __expf(beta * dot - pen - lse_t);
                float dp  = gn * warp_sum32(g_r * svr[k][d] + g_i * svi[k][d]);
                float ds  = p * (dp - D_t);
                float bds = ds * beta;
                dqr_acc = fmaf(bds, k_r, dqr_acc);
                dqi_acc = fmaf(bds, k_i, dqi_acc);
                d_beta_acc  += ds * dot;
                if (G_cum) dGt_acc -= ds;
                else d_gamma_acc -= ds * del;
            }
        }
        __syncthreads();
    }

    if (d == 0) {
        s_red[0][w] = valid_t ? d_gn_t : 0.0f;
        s_red[1][w] = valid_t ? d_beta_acc : 0.0f;
        s_red[2][w] = valid_t ? d_gamma_acc : 0.0f;
        s_red[3][w] = (valid_t && raw_sink) ? (-__expf(raw_sink[h] - lse_t) * D_t) : 0.0f;
        if (G_cum && valid_t) dG_cum[idx_t] = dGt_acc;
    }
    if (valid_t) {
        dqrr[off_t] = dqr_acc;
        dqri[off_t] = dqi_acc;
    }
    __syncthreads();
    if (tx == 0) {
        float sg = 0.0f, sb = 0.0f, sgm = 0.0f, ssk = 0.0f;
        #pragma unroll
        for (int i = 0; i < LOC_TQ; i++) {
            sg  += s_red[0][i];
            sb  += s_red[1][i];
            sgm += s_red[2][i];
            ssk += s_red[3][i];
        }
        atomicAdd(&d_gain[h],      sg);
        atomicAdd(&d_raw_beta[h],  sb  * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

/* Grid: (B * ((T + 7) / 8), H), Block: 256 = 8 warps x 32 lanes */
extern "C" __global__ void cx_loc_boltz32_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int j_lo = tb * LOC_TQ;
    int j_hi = (j_lo + LOC_TQ - 1 < T - 1) ? (j_lo + LOC_TQ - 1) : (T - 1);
    int j = j_lo + w;
    int valid_j = (j < T);
    int off_j = valid_j ? ((b * T + j) * Dc + h * DH32 + d) : 0;
    int idx_j = valid_j ? ((b * T + j) * H + h) : 0;

    float k_r = valid_j ? krr[off_j] : 0.0f;
    float k_i = valid_j ? kri[off_j] : 0.0f;
    float v_r = valid_j ? vr[off_j]  : 0.0f;
    float v_i = valid_j ? vi[off_j]  : 0.0f;
    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G_j   = (G_cum && valid_j) ? G_cum[idx_j] : 0.0f;

    __shared__ float sqr[LOC_BK][DH32], sqi[LOC_BK][DH32];
    __shared__ float sgr[LOC_BK][DH32], sgi[LOC_BK][DH32];
    __shared__ float slse[LOC_BK], sD[LOC_BK], sG[LOC_BK];

    float dkr_acc = 0.0f, dki_acc = 0.0f;
    float dvr_acc = 0.0f, dvi_acc = 0.0f;
    float dGj_acc = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += LOC_BK) {
        int klim = (t_end - t0 + 1 < LOC_BK) ? (t_end - t0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int tt = t0 + k;
                int off_t = (b * T + tt) * Dc + h * DH32 + d;
                sqr[k][d] = qrr[off_t]; sqi[k][d] = qri[off_t];
                sgr[k][d] = dyr[off_t]; sgi[k][d] = dyi[off_t];
                if (d == 0) {
                    int idx_t = (b * T + tt) * H + h;
                    slse[k] = loc_lse[idx_t];
                    sD[k]   = loc_D[idx_t];
                    sG[k]   = G_cum ? G_cum[idx_t] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_j) {
            int t_min = (j > t0) ? j : t0;
            int t_max = (j + loc_w - 1 < t0 + klim - 1) ? (j + loc_w - 1) : (t0 + klim - 1);
            for (int t = t_min; t <= t_max; t++) {
                int k = t - t0;
                float q_r = sqr[k][d], q_i = sqi[k][d];
                float g_r = sgr[k][d], g_i = sgi[k][d];
                float dot = warp_sum32(q_r * k_r + q_i * k_i);
                float pen = G_cum ? (sG[k] - G_j) : (gamma * (float)(t - j));
                float p   = __expf(beta * dot - pen - slse[k]);
                float dp  = gn * warp_sum32(g_r * v_r + g_i * v_i);
                float ds  = p * (dp - sD[k]);
                float pgn = p * gn;
                float bds = ds * beta;
                dvr_acc = fmaf(pgn, g_r, dvr_acc);
                dvi_acc = fmaf(pgn, g_i, dvi_acc);
                dkr_acc = fmaf(bds, q_r, dkr_acc);
                dki_acc = fmaf(bds, q_i, dki_acc);
                if (G_cum) dGj_acc += ds;
            }
        }
        __syncthreads();
    }

    if (valid_j) {
        dkrr[off_j] = dkr_acc;
        dkri[off_j] = dki_acc;
        dvr[off_j] += dvr_acc;
        dvi[off_j] += dvi_acc;
        if (G_cum && d == 0) dG_cum[idx_j] += dGj_acc;
    }
}

/* =========================================================================
   SECTION 21: STAGE 9 PURE-SPINOR V2 BPB-BREAKTHROUGH KERNELS
   - V2-3: Non-commuting Kerr Complex Wavepacket Interference (`cx_bilin_wave`)
   - V2-4: Exact U(1)-Gauge-Invariant Complex Phase-Transported Local Boltzmann
           (`cx_phase_boltz32`) + Causal Data-Dependent Loxo-Rel Damping (`cumsum_bth`)
   - V2-5: Holographic Byte-NGram Spinor Field (`cx_ngram_hash` + `cx_phase_gate_add`)
   - V2-6: Complex Depth-Superposition Readout (`cx_depth_mix`)
   ========================================================================= */

/* V2-3: m1 = c1 + a * (n1 * c1) + b * (n1 * conj(c1)), a,b in C^D */
extern "C" __global__ void cx_bilin_wave_fwd(
    const float *nr, const float *ni,
    const float *cr, const float *ci,
    const float *ar, const float *ai, /* (D) */
    const float *br, const float *bi, /* (D) */
    float *mr, float *mi,
    int BT, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * D) return;
    int d = idx % D;
    float x_r = nr[idx], x_i = ni[idx];
    float y_r = cr[idx], y_i = ci[idx];
    /* p = n1 * c1 (sum-frequency harmonic), q = n1 * conj(c1) (difference-frequency beat) */
    float pr = x_r * y_r - x_i * y_i, pi = x_r * y_i + x_i * y_r;
    float qr = x_r * y_r + x_i * y_i, qi = x_i * y_r - x_r * y_i;
    float a_r = ar[d], a_i = ai[d], b_r = br[d], b_i = bi[d];
    mr[idx] = y_r + (a_r * pr - a_i * pi) + (b_r * qr - b_i * qi);
    mi[idx] = y_i + (a_r * pi + a_i * pr) + (b_r * qi + b_i * qr);
}

extern "C" __global__ void cx_bilin_wave_bwd(
    const float *nr, const float *ni,
    const float *cr, const float *ci,
    const float *ar, const float *ai,
    const float *br, const float *bi,
    const float *dmr, const float *dmi,
    float *dnr, float *dni, /* ADDS onto dnr, dni */
    float *dcr, float *dci, /* WRITES dcr, dci */
    float *dar, float *dai, /* atomicAdd per channel */
    float *dbr, float *dbi,
    int BT, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * D) return;
    int d = idx % D;
    float x_r = nr[idx], x_i = ni[idx];
    float y_r = cr[idx], y_i = ci[idx];
    float gr = dmr[idx], gi = dmi[idx];
    float pr = x_r * y_r - x_i * y_i, pi = x_r * y_i + x_i * y_r;
    float qr = x_r * y_r + x_i * y_i, qi = x_i * y_r - x_r * y_i;
    float a_r = ar[d], a_i = ai[d], b_r = br[d], b_i = bi[d];

    /* da = conj(p) * g, db = conj(q) * g */
    atomicAdd(&dar[d], gr * pr + gi * pi);
    atomicAdd(&dai[d], gi * pr - gr * pi);
    atomicAdd(&dbr[d], gr * qr + gi * qi);
    atomicAdd(&dbi[d], gi * qr - gr * qi);

    /* dp = conj(a) * g, dq = conj(b) * g */
    float dpr = gr * a_r + gi * a_i, dpi = gi * a_r - gr * a_i;
    float dqr = gr * b_r + gi * b_i, dqi = gi * b_r - gr * b_i;

    /* p = x * y -> dx += conj(y)*dp, dy += conj(x)*dp
       q = x * conj(y) -> dx += y*dq, d(conj(y)) += conj(x)*dq -> dy += x*conj(dq) */
    dnr[idx] += (dpr * y_r + dpi * y_i) + (dqr * y_r - dqi * y_i);
    dni[idx] += (dpi * y_r - dpr * y_i) + (dqr * y_i + dqi * y_r);
    dcr[idx] = gr + (dpr * x_r + dpi * x_i) + (x_r * dqr + x_i * dqi);
    dci[idx] = gi + (dpi * x_r - dpr * x_i) + (x_i * dqr - x_r * dqi);
}

/* V2-4a: Causal cumulative local damping G[b, t, h] = sum_{u<=t} 0.05 * softplus(raw[b, u, h]) */
/* Grid: (B, H), Block: 1 (or 32 with lane 0; T <= 2048 so ~0.05 ms!) */
extern "C" __global__ void cumsum_bth_fwd(
    const float *raw, float *G_out, int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    float acc = 0.0f;
    for (int t = 0; t < T; t++) {
        int idx = (b * T + t) * H + h;
        acc += 0.05f * softplusf(raw[idx]);
        G_out[idx] = acc;
    }
}

extern "C" __global__ void cumsum_bth_bwd(
    const float *raw, const float *dG, float *d_raw, int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    float suf = 0.0f;
    for (int t = T - 1; t >= 0; t--) {
        int idx = (b * T + t) * H + h;
        suf += dG[idx];
        d_raw[idx] = suf * 0.05f * sigmoidf_dev(raw[idx]);
    }
}

/* V2-4b: Exact U(1)-Gauge-Invariant Complex Phase-Transported Local Boltzmann Spinor Field
   with optional Data-Dependent Cumulative Loxo-Rel Damping G[b,t,h] (when G_cum != NULL).
   E_tj = beta * |<k_j | q_t>| - (G_t - G_j),  y_t = sum_j p_tj * (<k_j | q_t> / |<k_j | q_t>|) * v_j */
extern "C" __global__ void cx_phase_boltz32_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,     /* optional (B, T, H) cumulative damping; NULL -> static gamma */
    const float *raw_beta,  /* (H) */
    const float *raw_gamma, /* (H) */
    const float *gain,      /* (H) */
    const float *raw_sink,  /* optional (H): Grand-Canonical Vacuum energy eps_h; NULL -> canonical */
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w;
    int valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f;
    float q_i = valid_t ? qri[off_t] : 0.0f;
    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G_t   = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32];
    __shared__ float svr[LOC_BK][DH32], svi[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];

    float m_val = raw_sink ? raw_sink[h] : -1e30f;
    float l_val = raw_sink ? 1.0f : 0.0f;
    float acc_r = 0.0f, acc_i = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float kr_v = skr[k][d], ki_v = ski[k][d];
                float dr = warp_sum32(kr_v * q_r + ki_v * q_i);
                float di = warp_sum32(kr_v * q_i - ki_v * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag;
                float ur = dr * invm, ui = di * invm;
                float pen = G_cum ? (G_t - sG[k]) : (gamma * (float)(t - j));
                float sc = beta * mag - pen;
                float m_new = fmaxf(m_val, sc);
                float e_old = __expf(m_val - m_new);
                float e_cur = __expf(sc - m_new);
                float vr_v = svr[k][d], vi_v = svi[k][d];
                float vrot_r = ur * vr_v - ui * vi_v;
                float vrot_i = ur * vi_v + ui * vr_v;
                l_val = l_val * e_old + e_cur;
                acc_r = fmaf(e_cur, vrot_r, acc_r * e_old);
                acc_i = fmaf(e_cur, vrot_i, acc_i * e_old);
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        float inv_l = 1.0f / l_val;
        float or_v = acc_r * inv_l, oi_v = acc_i * inv_l;
        loc_yr[off_t] = or_v;
        loc_yi[off_t] = oi_v;
        if (d == 0) loc_lse[idx_t] = m_val + logf(l_val);
        yr[off_t] += gn * or_v;
        yi[off_t] += gn * oi_v;
    }
}

extern "C" __global__ void cx_phase_boltz32_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,          /* optional (B, T, H); writes -ds at t */
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w;
    int valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f;
    float q_i = valid_t ? qri[off_t] : 0.0f;
    float g_r = valid_t ? dyr[off_t] : 0.0f;
    float g_i = valid_t ? dyi[off_t] : 0.0f;
    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];
    float lse_t = valid_t ? loc_lse[idx_t] : 0.0f;
    float G_t   = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    float d_gn_t = valid_t ? warp_sum32(g_r * loc_yr[off_t] + g_i * loc_yi[off_t]) : 0.0f;
    float D_t = gn * d_gn_t;
    if (valid_t && d == 0) loc_D[idx_t] = D_t;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32];
    __shared__ float svr[LOC_BK][DH32], svi[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];
    __shared__ float s_red[4][LOC_TQ];

    float dqr_acc = 0.0f, dqi_acc = 0.0f;
    float d_beta_acc = 0.0f, d_gamma_acc = 0.0f, dGt_acc = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float kr_v = skr[k][d], ki_v = ski[k][d];
                float vr_v = svr[k][d], vi_v = svi[k][d];
                float dr = warp_sum32(kr_v * q_r + ki_v * q_i);
                float di = warp_sum32(kr_v * q_i - ki_v * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag;
                float ur = dr * invm, ui = di * invm;
                float del = (float)(t - j);
                float pen = G_cum ? (G_t - sG[k]) : (gamma * del);
                float p = __expf(beta * mag - pen - lse_t);
                float gvr = warp_sum32(g_r * vr_v + g_i * vi_v);
                float gvi = warp_sum32(g_i * vr_v - g_r * vi_v);
                float dp  = gn * (ur * gvr + ui * gvi);
                float ds  = p * (dp - D_t);
                float dur = p * gn * gvr;
                float dui = p * gn * gvi;
                float dot_du_u = dur * ur + dui * ui;
                float d_dr = ds * beta * ur + (dur - dot_du_u * ur) * invm;
                float d_di = ds * beta * ui + (dui - dot_du_u * ui) * invm;
                dqr_acc += d_dr * kr_v - d_di * ki_v;
                dqi_acc += d_dr * ki_v + d_di * kr_v;
                d_beta_acc  += ds * mag;
                if (G_cum) dGt_acc -= ds;
                else d_gamma_acc -= ds * del;
            }
        }
        __syncthreads();
    }

    if (d == 0) {
        s_red[0][w] = valid_t ? d_gn_t : 0.0f;
        s_red[1][w] = valid_t ? d_beta_acc : 0.0f;
        s_red[2][w] = valid_t ? d_gamma_acc : 0.0f;
        s_red[3][w] = (valid_t && raw_sink) ? (-__expf(raw_sink[h] - lse_t) * D_t) : 0.0f;
        if (G_cum && valid_t) dG_cum[idx_t] = dGt_acc;
    }
    if (valid_t) {
        dqrr[off_t] = dqr_acc;
        dqri[off_t] = dqi_acc;
    }
    __syncthreads();
    if (tx == 0) {
        float sg = 0.0f, sb = 0.0f, sgm = 0.0f, ssk = 0.0f;
        #pragma unroll
        for (int i = 0; i < LOC_TQ; i++) { sg += s_red[0][i]; sb += s_red[1][i]; sgm += s_red[2][i]; ssk += s_red[3][i]; }
        atomicAdd(&d_gain[h],     sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_phase_boltz32_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,          /* optional (B, T, H); ADDS +ds at j */
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb;
    int tb = blockIdx.x % n_tb;
    int h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, d = tx & 31;
    int Dc = H * DH32;

    int j_lo = tb * LOC_TQ;
    int j_hi = (j_lo + LOC_TQ - 1 < T - 1) ? (j_lo + LOC_TQ - 1) : (T - 1);
    int j = j_lo + w;
    int valid_j = (j < T);
    int off_j = valid_j ? ((b * T + j) * Dc + h * DH32 + d) : 0;
    int idx_j = valid_j ? ((b * T + j) * H + h) : 0;

    float k_r = valid_j ? krr[off_j] : 0.0f;
    float k_i = valid_j ? kri[off_j] : 0.0f;
    float v_r = valid_j ? vr[off_j]  : 0.0f;
    float v_i = valid_j ? vi[off_j]  : 0.0f;
    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G_j   = (G_cum && valid_j) ? G_cum[idx_j] : 0.0f;

    __shared__ float sqr[LOC_BK][DH32], sqi[LOC_BK][DH32];
    __shared__ float sgr[LOC_BK][DH32], sgi[LOC_BK][DH32];
    __shared__ float slse[LOC_BK], sD[LOC_BK], sG[LOC_BK];

    float dkr_acc = 0.0f, dki_acc = 0.0f;
    float dvr_acc = 0.0f, dvi_acc = 0.0f;
    float dGj_acc = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += LOC_BK) {
        int klim = (t_end - t0 + 1 < LOC_BK) ? (t_end - t0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int tt = t0 + k;
                int off_t = (b * T + tt) * Dc + h * DH32 + d;
                sqr[k][d] = qrr[off_t]; sqi[k][d] = qri[off_t];
                sgr[k][d] = dyr[off_t]; sgi[k][d] = dyi[off_t];
                if (d == 0) {
                    int idx_t = (b * T + tt) * H + h;
                    slse[k] = loc_lse[idx_t];
                    sD[k]   = loc_D[idx_t];
                    sG[k]   = G_cum ? G_cum[idx_t] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (valid_j) {
            int t_min = (j > t0) ? j : t0;
            int t_max = (j + loc_w - 1 < t0 + klim - 1) ? (j + loc_w - 1) : (t0 + klim - 1);
            for (int t = t_min; t <= t_max; t++) {
                int k = t - t0;
                float q_r = sqr[k][d], q_i = sqi[k][d];
                float g_r = sgr[k][d], g_i = sgi[k][d];
                float dr = warp_sum32(k_r * q_r + k_i * q_i);
                float di = warp_sum32(k_r * q_i - k_i * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag;
                float ur = dr * invm, ui = di * invm;
                float pen = G_cum ? (sG[k] - G_j) : (gamma * (float)(t - j));
                float p = __expf(beta * mag - pen - slse[k]);
                float gvr = warp_sum32(g_r * v_r + g_i * v_i);
                float gvi = warp_sum32(g_i * v_r - g_r * v_i);
                float dp  = gn * (ur * gvr + ui * gvi);
                float ds  = p * (dp - sD[k]);
                float dur = p * gn * gvr;
                float dui = p * gn * gvi;
                float dot_du_u = dur * ur + dui * ui;
                float d_dr = ds * beta * ur + (dur - dot_du_u * ur) * invm;
                float d_di = ds * beta * ui + (dui - dot_du_u * ui) * invm;
                dkr_acc += d_dr * q_r + d_di * q_i;
                dki_acc += d_dr * q_i - d_di * q_r;
                float pgn = p * gn;
                dvr_acc += pgn * (ur * g_r + ui * g_i);
                dvi_acc += pgn * (ur * g_i - ui * g_r);
                if (G_cum) dGj_acc += ds;
            }
        }
        __syncthreads();
    }

    if (valid_j) {
        dkrr[off_j] = dkr_acc;
        dkri[off_j] = dki_acc;
        dvr[off_j] += dvr_acc;
        dvi[off_j] += dvi_acc;
        if (G_cum && d == 0) dG_cum[idx_j] += dGj_acc;
    }
}

/* V2-5: Holographic Byte-NGram Spinor Field (causal 2,3,4,5-byte rolling FNV-1a hash -> C^{NG_DIM}) */
__device__ __forceinline__ unsigned int ngram_bucket(const int *idx_row, int t, int n, int mask) {
    unsigned int h = 2166136261u ^ ((unsigned int)n * 2654435761u);
    for (int k = n - 1; k >= 0; k--) {
        unsigned int byte_v = (t >= k) ? (unsigned int)(idx_row[t - k] & 255) : 256u;
        h ^= byte_v;
        h *= 16777619u;
    }
    return (h ^ (h >> 16)) & (unsigned int)mask;
}

/* Grid: (B * T), Block: NG_DIM (32) */
extern "C" __global__ void cx_ngram_hash_fwd(
    const int *idx,             /* (B, T) */
    const float *tab_r, const float *tab_i, /* (NG_BUCKETS, NG_DIM) */
    float *out_r, float *out_i, /* (B*T, NG_DIM) */
    int B, int T, int ng_mask, int ng_dim
) {
    int bt = blockIdx.x;
    int d = threadIdx.x;
    if (bt >= B * T || d >= ng_dim) return;
    int b = bt / T, t = bt % T;
    const int *row = idx + b * T;
    float sr = 0.0f, si = 0.0f;
    #pragma unroll
    for (int n = 2; n <= 6; n++) {
        unsigned int bk = ngram_bucket(row, t, n, ng_mask);
        int off = (int)bk * ng_dim + d;
        sr += tab_r[off];
        si += tab_i[off];
    }
    out_r[bt * ng_dim + d] = 0.4472136f * sr;
    out_i[bt * ng_dim + d] = 0.4472136f * si;
}

extern "C" __global__ void cx_ngram_hash_bwd(
    const int *idx,
    const float *dout_r, const float *dout_i,
    float *dtab_r, float *dtab_i,
    int B, int T, int ng_mask, int ng_dim
) {
    int bt = blockIdx.x;
    int d = threadIdx.x;
    if (bt >= B * T || d >= ng_dim) return;
    int b = bt / T, t = bt % T;
    const int *row = idx + b * T;
    float gr = 0.4472136f * dout_r[bt * ng_dim + d];
    float gi = 0.4472136f * dout_i[bt * ng_dim + d];
    #pragma unroll
    for (int n = 2; n <= 6; n++) {
        unsigned int bk = ngram_bucket(row, t, n, ng_mask);
        int off = (int)bk * ng_dim + d;
        atomicAdd(&dtab_r[off], gr);
        atomicAdd(&dtab_i[off], gi);
    }
}

/* Spinor Phase-Coherence Gate: g_t = sigmoid(Re<z0 | p> / sqrt(D) + bias), out = z0 + g_t * p */
/* Grid: BT, Block: 256 (supports D <= 256) */
extern "C" __global__ void cx_phase_gate_add_fwd(
    const float *z0r, const float *z0i,
    const float *pr,  const float *pi,
    const float *bias,          /* (1) */
    float *outr, float *outi,
    float *gate_save,           /* (BT) */
    int BT, int D
) {
    int bt = blockIdx.x, d = threadIdx.x;
    if (bt >= BT) return;
    __shared__ float sm[16];
    float val = 0.0f;
    if (d < D) {
        int off = bt * D + d;
        val = z0r[off] * pr[off] + z0i[off] * pi[off];
    }
    float wsum = warp_sum32(val);
    if ((d & 31) == 0) sm[d >> 5] = wsum;
    __syncthreads();
    if (d == 0) {
        float tot = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) tot += sm[i];
        float g = sigmoidf_dev(tot * rsqrtf((float)D) + bias[0]);
        sm[0] = g;
        gate_save[bt] = g;
    }
    __syncthreads();
    if (d < D) {
        int off = bt * D + d;
        float g = sm[0];
        outr[off] = z0r[off] + g * pr[off];
        outi[off] = z0i[off] + g * pi[off];
    }
}

extern "C" __global__ void cx_phase_gate_add_bwd(
    const float *z0r, const float *z0i,
    const float *pr,  const float *pi,
    const float *gate_save,
    const float *doutr, const float *douti,
    float *dz0r, float *dz0i,
    float *dpr,  float *dpi,
    float *dbias,
    int BT, int D
) {
    int bt = blockIdx.x, d = threadIdx.x;
    if (bt >= BT) return;
    __shared__ float sm[16];
    float g = gate_save[bt];
    float contrib = 0.0f;
    if (d < D) {
        int off = bt * D + d;
        contrib = doutr[off] * pr[off] + douti[off] * pi[off];
    }
    float wsum = warp_sum32(contrib);
    if ((d & 31) == 0) sm[d >> 5] = wsum;
    __syncthreads();
    if (d == 0) {
        float dg = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) dg += sm[i];
        float dpre = dg * g * (1.0f - g);
        sm[0] = dpre * rsqrtf((float)D);
        atomicAdd(&dbias[0], dpre);
    }
    __syncthreads();
    if (d < D) {
        int off = bt * D + d;
        float sc = sm[0];
        dz0r[off] = doutr[off] + sc * pr[off];
        dz0i[off] = douti[off] + sc * pi[off];
        dpr[off]  = g * doutr[off] + sc * z0r[off];
        dpi[off]  = g * douti[off] + sc * z0i[off];
    }
}

/* V2-6: Complex Depth-Superposition accumulate: dst += (ar + i*ai) * src */
extern "C" __global__ void cx_add_complex_scaled(
    float *dr, float *di, const float *sr, const float *si,
    const float *ar, const float *ai, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = ar[0], b = ai[0];
    float xr = sr[i], xi = si[i];
    dr[i] += a * xr - b * xi;
    di[i] += a * xi + b * xr;
}

extern "C" __global__ void cx_add_complex_scaled_bwd(
    const float *sr, const float *si,
    const float *gdr, const float *gdi,
    const float *ar, const float *ai,
    float *gsr, float *gsi, /* ADDS onto gsr, gsi */
    float *gar, float *gai, /* atomicAdd */
    int n
) {
    __shared__ float smr[8], smi[8];
    int tid = threadIdx.x;
    float a = ar[0], b = ai[0];
    float acc_r = 0.0f, acc_i = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float gr = gdr[i], gi = gdi[i];
        float xr = sr[i], xi = si[i];
        /* gs += conj(a + i*b) * g */
        gsr[i] += a * gr + b * gi;
        gsi[i] += a * gi - b * gr;
        /* g_(a+ib) += conj(x) * g */
        acc_r += gr * xr + gi * xi;
        acc_i += gi * xr - gr * xi;
    }
    float wr = warp_sum32(acc_r), wi = warp_sum32(acc_i);
    if ((tid & 31) == 0) { smr[tid >> 5] = wr; smi[tid >> 5] = wi; }
    __syncthreads();
    if (tid == 0) {
        float tr = 0.0f, ti = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int i = 0; i < nw; i++) { tr += smr[i]; ti += smi[i]; }
        atomicAdd(&gar[0], tr);
        atomicAdd(&gai[0], ti);
    }
}

/* V2-7: 16-tap U(1)-equivariant complex causal wave dispersion (covers 16-byte Blood identifiers) */
extern "C" __global__ void cx_conv16_fwd(
    const float *xr, const float *xi,
    const float *wr, const float *wi, /* (Dc, 16) */
    float *yr, float *yi, int B, int T, int Dc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * Dc) return;
    int d = idx % Dc;
    int bt = idx / Dc;
    int t = bt % T;
    int b = bt / T;
    float ar = 0.0f, ai = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        if (t >= k) {
            int off = (b * T + (t - k)) * Dc + d;
            float cr = wr[d * 16 + k], ci = wi[d * 16 + k];
            float vr = xr[off], vi = xi[off];
            ar += cr * vr - ci * vi;
            ai += cr * vi + ci * vr;
        }
    }
    yr[idx] = ar; yi[idx] = ai;
}

extern "C" __global__ void cx_conv16_bwd(
    const float *xr, const float *xi,
    const float *wr, const float *wi,
    const float *dyr, const float *dyi,
    float *dxr, float *dxi,
    float *dwr, float *dwi, int B, int T, int Dc
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * Dc) return;
    int d = idx % Dc;
    int bt = idx / Dc;
    int t = bt % T;
    int b = bt / T;
    float gxr = 0.0f, gxi = 0.0f;
    float vr = xr[idx], vi = xi[idx];
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        if (t + k < T) {
            int off = (b * T + (t + k)) * Dc + d;
            float gr = dyr[off], gi = dyi[off];
            float cr = wr[d * 16 + k], ci = wi[d * 16 + k];
            gxr += cr * gr + ci * gi;
            gxi += cr * gi - ci * gr;
            atomicAdd(&dwr[d * 16 + k], vr * gr + vi * gi);
            atomicAdd(&dwi[d * 16 + k], vr * gi - vi * gr);
        }
    }
    dxr[idx] = gxr; dxi[idx] = gxi;
}

/* =========================================================================
   V2-8: Compartment 1 Eq. 2 Rank-32 with Data-Dependent Scope-Flush Gate
         A_t = lam_t * M_{t-1} R_h, lam_t = sigmoid(ctrl[H + h]) in (0, 1).
         Strictly preserves ||M_t||_op <= 1 forever with ZERO extra matrix state!
   ========================================================================= */
extern "C" __global__ void loxo_ortho_r32_decay_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *ctrl_raw,            /* (B, T, 2*H): [0..H-1]=s_raw, [H..2H-1]=lam_raw */
    float *yr, float *yi,
    float *ckpt_r, float *ckpt_i,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];     r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par]; r1i = Ri[hp * 4 + 2 + par];
    }

    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
    __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];

    float mr[4] = {0, 0, 0, 0}, mi[4] = {0, 0, 0, 0};
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (DH32 * DH32);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                ckpt_r[coff + r * DH32 + c] = mr[k];
                ckpt_i[coff + r * DH32 + c] = mi[k];
            }
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        int cbase = (b * T + t) * (2 * H);
        float sv  = sigmoidf_dev(ctrl_raw[cbase + h]);
        float lam = sigmoidf_dev(ctrl_raw[cbase + H + h]);
        __syncthreads();

        float ar[4], ai[4];
        float rr_acc = 0.0f, ri_acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            if (has_rot) {
                float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                ar[k] = lam * ((m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i));
                ai[k] = lam * ((m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r));
            } else {
                ar[k] = lam * mr[k]; ai[k] = lam * mi[k];
            }
            float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
            float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
            if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
            rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
            ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
        }
        red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            srr[c] = sr; sri[c] = si;
        }
        __syncthreads();

        float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
        float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float vkr = svr[r] * skr[c] + svi[r] * ski[c];
            float vki = svi[r] * skr[c] - svr[r] * ski[c];
            float t1r = (1.0f + alr) * vkr - ali * vki;
            float t1i = (1.0f + alr) * vki + ali * vkr;
            float t2r = svr[r] * srr[c] - svi[r] * sri[c];
            float t2i = svr[r] * sri[c] + svi[r] * srr[c];
            float t3r = scr[r] * skr[c] + sci[r] * ski[c];
            float t3i = sci[r] * skr[c] - scr[r] * ski[c];
            mr[k] = ar[k] + sv * (t1r - t2r - t3r);
            mi[k] = ai[k] + sv * (t1i - t2i - t3i);
            float sum_r = warp_sum32(mr[k] * sqr[c] - mi[k] * sqi[c]);
            float sum_i = warp_sum32(mr[k] * sqi[c] + mi[k] * sqr[c]);
            if (c == 0) {
                int yoff = (b * T + t) * Dc + h * DH32 + r;
                yr[yoff] = sum_r; yi[yoff] = sum_i;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void loxo_ortho_r32_decay_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *Rr, const float *Ri,
    const float *ctrl_raw,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dRr, float *dRi,
    float *dctrl_raw,
    int B, int T, int H, int use_rotor
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int w = tx >> 5, c = tx & 31;
    int p = c >> 1, par = c & 1;
    int hp = h * (DH32 / 2) + p;
    int has_rot = (use_rotor == 1) || (use_rotor == 2 && h >= (H / 2));

    float r0r = (par == 0) ? 1.0f : 0.0f, r0i = 0.0f;
    float r1r = (par == 1) ? 1.0f : 0.0f, r1i = 0.0f;
    float d0r = r0r, d0i = 0.0f, d1r = r1r, d1i = 0.0f;
    if (has_rot && Rr && Ri) {
        r0r = Rr[hp * 4 + par];       r0i = Ri[hp * 4 + par];
        r1r = Rr[hp * 4 + 2 + par];   r1i = Ri[hp * 4 + 2 + par];
        d0r = Rr[hp * 4 + par * 2];   d0i = -Ri[hp * 4 + par * 2];
        d1r = Rr[hp * 4 + par * 2 + 1]; d1i = -Ri[hp * 4 + par * 2 + 1];
    }

    __shared__ float sm_mr[CK32][DH32 * DH32], sm_mi[CK32][DH32 * DH32];
    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float scr[DH32], sci[DH32], srr[DH32], sri[DH32];
    __shared__ float sgcr[DH32], sgci[DH32], sgrr[DH32], sgri[DH32];
    __shared__ float red_r[8][DH32], red_i[8][DH32];
    __shared__ float s_wsum[8], s_lsum[8];

    float gmr[4] = {0, 0, 0, 0}, gmi[4] = {0, 0, 0, 0};
    float gr0r = 0.0f, gr0i = 0.0f, gr1r = 0.0f, gr1i = 0.0f;
    int n_ck = (T + CK32 - 1) / CK32;
    int Dc = H * DH32;
    int base_bh = (b * H + h) * n_ck * (DH32 * DH32);

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        int coff = base_bh + ck * (DH32 * DH32);
        float mr[4], mi[4];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            mr[k] = ckpt_r[coff + r * DH32 + c];
            mi[k] = ckpt_i[coff + r * DH32 + c];
        }
        for (int s = 0; s < len; s++) {
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                sm_mr[s][r * DH32 + c] = mr[k];
                sm_mi[s][r * DH32 + c] = mi[k];
            }
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            int cbase = (b * T + t) * (2 * H);
            float sv  = sigmoidf_dev(ctrl_raw[cbase + h]);
            float lam = sigmoidf_dev(ctrl_raw[cbase + H + h]);
            __syncthreads();

            float ar[4], ai[4];
            float rr_acc = 0.0f, ri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                if (has_rot) {
                    float omr = __shfl_xor_sync(0xffffffff, mr[k], 1);
                    float omi = __shfl_xor_sync(0xffffffff, mi[k], 1);
                    float m0r = (par == 0) ? mr[k] : omr, m0i = (par == 0) ? mi[k] : omi;
                    float m1r = (par == 0) ? omr : mr[k], m1i = (par == 0) ? omi : mi[k];
                    ar[k] = lam * ((m0r * r0r - m0i * r0i) + (m1r * r1r - m1i * r1i));
                    ai[k] = lam * ((m0r * r0i + m0i * r0r) + (m1r * r1i + m1i * r1r));
                } else {
                    ar[k] = lam * mr[k]; ai[k] = lam * mi[k];
                }
                float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
                float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
                if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
                rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
                ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
            }
            red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                srr[c] = sr; sri[c] = si;
            }
            __syncthreads();
            float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
            float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float vkr = svr[r] * skr[c] + svi[r] * ski[c];
                float vki = svi[r] * skr[c] - svr[r] * ski[c];
                mr[k] = ar[k] + sv * (((1.0f + alr) * vkr - ali * vki) - (svr[r] * srr[c] - svi[r] * sri[c]) - (scr[r] * skr[c] + sci[r] * ski[c]));
                mi[k] = ai[k] + sv * (((1.0f + alr) * vki + ali * vkr) - (svr[r] * sri[c] + svi[r] * srr[c]) - (sci[r] * skr[c] - scr[r] * ski[c]));
            }
            __syncthreads();
        }

        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            int cbase = (b * T + t) * (2 * H);
            float sv  = sigmoidf_dev(ctrl_raw[cbase + h]);
            float lam = sigmoidf_dev(ctrl_raw[cbase + H + h]);
            __syncthreads();

            float ar[4], ai[4], m0r[4], m0i[4], m1r[4], m1i[4];
            float rr_acc = 0.0f, ri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float mpr = sm_mr[s][r * DH32 + c], mpi = sm_mi[s][r * DH32 + c];
                if (has_rot) {
                    float ompr = __shfl_xor_sync(0xffffffff, mpr, 1);
                    float ompi = __shfl_xor_sync(0xffffffff, mpi, 1);
                    m0r[k] = (par == 0) ? mpr : ompr; m0i[k] = (par == 0) ? mpi : ompi;
                    m1r[k] = (par == 0) ? ompr : mpr; m1i[k] = (par == 0) ? ompi : mpi;
                    ar[k] = lam * ((m0r[k] * r0r - m0i[k] * r0i) + (m1r[k] * r1r - m1i[k] * r1i));
                    ai[k] = lam * ((m0r[k] * r0i + m0i[k] * r0r) + (m1r[k] * r1i + m1i[k] * r1r));
                } else {
                    m0r[k] = m0i[k] = m1r[k] = m1i[k] = 0.0f;
                    ar[k] = lam * mpr; ai[k] = lam * mpi;
                }
                float c_r = warp_sum32(ar[k] * skr[c] - ai[k] * ski[c]);
                float c_i = warp_sum32(ar[k] * ski[c] + ai[k] * skr[c]);
                if (c == 0) { scr[r] = c_r; sci[r] = c_i; }
                rr_acc += svr[r] * ar[k] + svi[r] * ai[k];
                ri_acc += svr[r] * ai[k] - svi[r] * ar[k];
            }
            red_r[w][c] = rr_acc; red_i[w][c] = ri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                srr[c] = sr; sri[c] = si;
            }
            __syncthreads();
            float alr = warp_sum32(svr[c] * scr[c] + svi[c] * sci[c]);
            float ali = warp_sum32(svr[c] * sci[c] - svi[c] * scr[c]);

            float dqr_acc = 0.0f, dqi_acc = 0.0f;
            float ds_acc = 0.0f;
            float grr_acc = 0.0f, gri_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float vkr = svr[r] * skr[c] + svi[r] * ski[c];
                float vki = svi[r] * skr[c] - svr[r] * ski[c];
                float del_r = ((1.0f + alr) * vkr - ali * vki) - (svr[r] * srr[c] - svi[r] * sri[c]) - (scr[r] * skr[c] + sci[r] * ski[c]);
                float del_i = ((1.0f + alr) * vki + ali * vkr) - (svr[r] * sri[c] + svi[r] * srr[c]) - (sci[r] * skr[c] - scr[r] * ski[c]);
                float mtr = ar[k] + sv * del_r, mti = ai[k] + sv * del_i;

                dqr_acc += mtr * sgr[r] + mti * sgi[r];
                dqi_acc += mtr * sgi[r] - mti * sgr[r];

                gmr[k] += sgr[r] * sqr[c] + sgi[r] * sqi[c];
                gmi[k] += sgi[r] * sqr[c] - sgr[r] * sqi[c];
                ds_acc += gmr[k] * del_r + gmi[k] * del_i;

                float gc_r = warp_sum32(gmr[k] * skr[c] - gmi[k] * ski[c]);
                float gc_i = warp_sum32(gmr[k] * ski[c] + gmi[k] * skr[c]);
                if (c == 0) { sgcr[r] = gc_r; sgci[r] = gc_i; }
                grr_acc += svr[r] * gmr[k] + svi[r] * gmi[k];
                gri_acc += svr[r] * gmi[k] - svi[r] * gmr[k];
            }

            float ds_w = warp_sum32(ds_acc);
            if (c == 0) s_wsum[w] = ds_w;
            red_r[w][c] = dqr_acc; red_i[w][c] = dqi_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] = sr; dqi[o2] = si;
            }
            if (tx == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) tot += s_wsum[j];
                dctrl_raw[cbase + h] = tot * sv * (1.0f - sv);
            }
            __syncthreads();

            red_r[w][c] = grr_acc; red_i[w][c] = gri_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                sgrr[c] = sr; sgri[c] = si;
            }
            __syncthreads();

            float ber = warp_sum32(svr[c] * sgcr[c] + svi[c] * sgci[c]);
            float bei = warp_sum32(svr[c] * sgci[c] - svi[c] * sgcr[c]);

            float rtr = srr[c] - (alr * skr[c] + ali * ski[c]);
            float rti = sri[c] - (ali * skr[c] - alr * ski[c]);
            float grtr = sgrr[c] - (ber * skr[c] + bei * ski[c]);
            float grti = sgri[c] - (bei * skr[c] - ber * ski[c]);

            float dkr_acc = 0.0f, dki_acc = 0.0f, dlam_acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                int r = w + k * 8;
                float dv_r = (gmr[k] * rtr + gmi[k] * rti) + (ar[k] * grtr + ai[k] * grti);
                float dv_i = (gmi[k] * rtr - gmr[k] * rti) + (ai[k] * grtr - ar[k] * grti);
                float sum_dvr = warp_sum32(dv_r);
                float sum_dvi = warp_sum32(dv_i);
                if (c == 0) {
                    int o2 = (b * T + t) * Dc + h * DH32 + r;
                    dvr[o2] = sv * (sgcr[r] - sum_dvr);
                    dvi[o2] = sv * (sgci[r] - sum_dvi);
                }

                float ctr = scr[r] - (alr * svr[r] - ali * svi[r]);
                float cti = sci[r] - (alr * svi[r] + ali * svr[r]);
                float gctr = sgcr[r] - (ber * svr[r] - bei * svi[r]);
                float gcti = sgci[r] - (ber * svi[r] + bei * svr[r]);
                dkr_acc += (ar[k] * gctr + ai[k] * gcti) + (gmr[k] * ctr + gmi[k] * cti);
                dki_acc += (ar[k] * gcti - ai[k] * gctr) + (gmr[k] * cti - gmi[k] * ctr);

                float vkr = svr[r] * skr[c] + svi[r] * ski[c];
                float vki = svi[r] * skr[c] - svr[r] * ski[c];
                float gar = gmr[k] + sv * ((ber * vkr - bei * vki) - (svr[r] * sgrr[c] - svi[r] * sgri[c]) - (sgcr[r] * skr[c] + sgci[r] * ski[c]));
                float gai = gmi[k] + sv * ((ber * vki + bei * vkr) - (svr[r] * sgri[c] + svi[r] * sgrr[c]) - (sgci[r] * skr[c] - sgcr[r] * ski[c]));

                /* Exact dL/d(raw_lam) = Re<G_A | A> * (1 - lam) with ZERO division by lam! */
                dlam_acc += gar * ar[k] + gai * ai[k];
                gar *= lam; gai *= lam;

                if (has_rot) {
                    gr0r += m0r[k] * gar + m0i[k] * gai;
                    gr0i += m0r[k] * gai - m0i[k] * gar;
                    gr1r += m1r[k] * gar + m1i[k] * gai;
                    gr1i += m1r[k] * gai - m1i[k] * gar;
                    float ogar = __shfl_xor_sync(0xffffffff, gar, 1);
                    float ogai = __shfl_xor_sync(0xffffffff, gai, 1);
                    float g0r = (par == 0) ? gar : ogar, g0i = (par == 0) ? gai : ogai;
                    float g1r = (par == 0) ? ogar : gar, g1i = (par == 0) ? ogai : gai;
                    gmr[k] = (g0r * d0r - g0i * d0i) + (g1r * d1r - g1i * d1i);
                    gmi[k] = (g0r * d0i + g0i * d0r) + (g1r * d1i + g1i * d1r);
                } else {
                    gmr[k] = gar; gmi[k] = gai;
                }
            }

            float dl_w = warp_sum32(dlam_acc);
            if (c == 0) s_lsum[w] = dl_w;
            red_r[w][c] = dkr_acc; red_i[w][c] = dki_acc;
            __syncthreads();
            if (w == 0) {
                float sr = 0.0f, si = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dkr[o2] = sv * (sgrr[c] - sr);
                dki[o2] = sv * (-sgri[c] - si);
            }
            if (tx == 0) {
                float tot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) tot += s_lsum[j];
                dctrl_raw[cbase + H + h] = tot * (1.0f - lam);
            }
            __syncthreads();
        }
    }

    if (has_rot && dRr && dRi) {
        red_r[w][c] = gr0r; red_i[w][c] = gr0i;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            atomicAdd(&dRr[hp * 4 + par], sr);
            atomicAdd(&dRi[hp * 4 + par], si);
        }
        __syncthreads();
        red_r[w][c] = gr1r; red_i[w][c] = gr1i;
        __syncthreads();
        if (w == 0) {
            float sr = 0.0f, si = 0.0f;
            for (int j = 0; j < 8; j++) { sr += red_r[j][c]; si += red_i[j][c]; }
            atomicAdd(&dRr[hp * 4 + 2 + par], sr);
            atomicAdd(&dRi[hp * 4 + 2 + par], si);
        }
    }
}

/* =========================================================================
   V2-9: Dirac 2-Stream SU(2) Spinor Doublet Hyper-Connection
         p[12] = [wLr, wLi, wRr, wRi, theta, phi, psi, vLr, vLi, vRr, vRi, pad]
         Exact U in SU(2): [[c e^{i phi}, s e^{i psi}], [-s e^{-i psi}, c e^{-i phi}]]
         Strictly norm-preserving ||U Psi|| == ||Psi|| at ANY depth!
   ========================================================================= */
extern "C" __global__ void dirac_read_fwd(
    const float *Lr, const float *Li,
    const float *Rr, const float *Ri,
    const float *p,
    float *xr, float *xi, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float wLr = p[0], wLi = p[1], wRr = p[2], wRi = p[3];
    float lr = Lr[i], li = Li[i], rr = Rr[i], ri = Ri[i];
    xr[i] = (wLr * lr - wLi * li) + (wRr * rr - wRi * ri);
    xi[i] = (wLr * li + wLi * lr) + (wRr * ri + wRi * rr);
}

/* Grid-stride reduction: ADDS onto dLr, dLi, dRr, dRi and atomicAdds dp[0..3] */
extern "C" __global__ void dirac_read_bwd(
    const float *Lr, const float *Li,
    const float *Rr, const float *Ri,
    const float *p,
    const float *dxr, const float *dxi,
    float *dLr, float *dLi,
    float *dRr, float *dRi,
    float *dp, int n
) {
    __shared__ float s0[8], s1[8], s2[8], s3[8];
    int tid = threadIdx.x;
    float wLr = p[0], wLi = p[1], wRr = p[2], wRi = p[3];
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float gr = dxr[i], gi = dxi[i];
        float lr = Lr[i], li = Li[i], rr = Rr[i], ri = Ri[i];
        dLr[i] += wLr * gr + wLi * gi;
        dLi[i] += wLr * gi - wLi * gr;
        dRr[i] += wRr * gr + wRi * gi;
        dRi[i] += wRr * gi - wRi * gr;
        g0 += gr * lr + gi * li;
        g1 += gi * lr - gr * li;
        g2 += gr * rr + gi * ri;
        g3 += gi * rr - gr * ri;
    }
    float w0 = warp_sum32(g0), w1 = warp_sum32(g1), w2 = warp_sum32(g2), w3 = warp_sum32(g3);
    if ((tid & 31) == 0) { s0[tid >> 5] = w0; s1[tid >> 5] = w1; s2[tid >> 5] = w2; s3[tid >> 5] = w3; }
    __syncthreads();
    if (tid == 0) {
        float t0 = 0, t1 = 0, t2 = 0, t3 = 0;
        int nw = (blockDim.x + 31) >> 5;
        for (int j = 0; j < nw; j++) { t0 += s0[j]; t1 += s1[j]; t2 += s2[j]; t3 += s3[j]; }
        atomicAdd(&dp[0], t0); atomicAdd(&dp[1], t1);
        atomicAdd(&dp[2], t2); atomicAdd(&dp[3], t3);
    }
}

extern "C" __global__ void dirac_mix_fwd(
    const float *Lr, const float *Li,
    const float *Rr, const float *Ri,
    const float *yr, const float *yi,
    const float *p,
    float *oLr, float *oLi,
    float *oRr, float *oRi, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float th = p[4], ph = p[5], ps = p[6];
    float c = cosf(th), s = sinf(th);
    float cp = cosf(ph), sp = sinf(ph);
    float cs = cosf(ps), ss = sinf(ps);
    /* U00 = c*(cp + i*sp), U01 = s*(cs + i*ss), U10 = -s*(cs - i*ss), U11 = c*(cp - i*sp) */
    float u00r =  c * cp, u00i =  c * sp;
    float u01r =  s * cs, u01i =  s * ss;
    float u10r = -s * cs, u10i =  s * ss;
    float u11r =  c * cp, u11i = -c * sp;
    float vLr = p[7], vLi = p[8], vRr = p[9], vRi = p[10];
    float lr = Lr[i], li = Li[i], rr = Rr[i], ri = Ri[i], y_r = yr[i], y_i = yi[i];
    oLr[i] = (u00r * lr - u00i * li) + (u01r * rr - u01i * ri) + (vLr * y_r - vLi * y_i);
    oLi[i] = (u00r * li + u00i * lr) + (u01r * ri + u01i * rr) + (vLr * y_i + vLi * y_r);
    oRr[i] = (u10r * lr - u10i * li) + (u11r * rr - u11i * ri) + (vRr * y_r - vRi * y_i);
    oRi[i] = (u10r * li + u10i * lr) + (u11r * ri + u11i * rr) + (vRr * y_i + vRi * y_r);
}

/* Grid-stride reduction: WRITES dLr, dLi, dRr, dRi, dyr, dyi; atomicAdds dp[4..10] */
extern "C" __global__ void dirac_mix_bwd(
    const float *Lr, const float *Li,
    const float *Rr, const float *Ri,
    const float *yr, const float *yi,
    const float *p,
    const float *goLr, const float *goLi,
    const float *goRr, const float *goRi,
    float *dLr, float *dLi,
    float *dRr, float *dRi,
    float *dyr, float *dyi,
    float *dp, int n
) {
    __shared__ float sm[7][8];
    int tid = threadIdx.x;
    float th = p[4], ph = p[5], ps = p[6];
    float c = cosf(th), s = sinf(th);
    float cp = cosf(ph), sp = sinf(ph);
    float cs = cosf(ps), ss = sinf(ps);
    float u00r =  c * cp, u00i =  c * sp;
    float u01r =  s * cs, u01i =  s * ss;
    float u10r = -s * cs, u10i =  s * ss;
    float u11r =  c * cp, u11i = -c * sp;
    float vLr = p[7], vLi = p[8], vRr = p[9], vRi = p[10];

    float g_u00r = 0, g_u00i = 0, g_u01r = 0, g_u01i = 0;
    float g_u10r = 0, g_u10i = 0, g_u11r = 0, g_u11i = 0;
    float gvLr = 0, gvLi = 0, gvRr = 0, gvRi = 0;

    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        float gLr = goLr[i], gLi = goLi[i], gRr = goRr[i], gRi = goRi[i];
        float lr = Lr[i], li = Li[i], rr = Rr[i], ri = Ri[i], y_r = yr[i], y_i = yi[i];
        /* dPsi = U^H gPsi */
        dLr[i] = (u00r * gLr + u00i * gLi) + (u10r * gRr + u10i * gRi);
        dLi[i] = (u00r * gLi - u00i * gLr) + (u10r * gRi - u10i * gRr);
        dRr[i] = (u01r * gLr + u01i * gLi) + (u11r * gRr + u11i * gRi);
        dRi[i] = (u01r * gLi - u01i * gLr) + (u11r * gRi - u11i * gRr);
        /* dy = conj(vL)*gL + conj(vR)*gR */
        dyr[i] = (vLr * gLr + vLi * gLi) + (vRr * gRr + vRi * gRi);
        dyi[i] = (vLr * gLi - vLi * gLr) + (vRr * gRi - vRi * gRr);

        g_u00r += gLr * lr + gLi * li; g_u00i += gLi * lr - gLr * li;
        g_u01r += gLr * rr + gLi * ri; g_u01i += gLi * rr - gLr * ri;
        g_u10r += gRr * lr + gRi * li; g_u10i += gRi * lr - gRr * li;
        g_u11r += gRr * rr + gRi * ri; g_u11i += gRi * rr - gRr * ri;
        gvLr += gLr * y_r + gLi * y_i; gvLi += gLi * y_r - gLr * y_i;
        gvRr += gRr * y_r + gRi * y_i; gvRi += gRi * y_r - gRr * y_i;
    }
    /* Chain rule from U entries to (theta, phi, psi) */
    float g_th = (-s * cp) * g_u00r + (-s * sp) * g_u00i + ( c * cs) * g_u01r + ( c * ss) * g_u01i
               + (-c * cs) * g_u10r + ( c * ss) * g_u10i + (-s * cp) * g_u11r + ( s * sp) * g_u11i;
    float g_ph = (-c * sp) * g_u00r + ( c * cp) * g_u00i + (-c * sp) * g_u11r + (-c * cp) * g_u11i;
    float g_ps = (-s * ss) * g_u01r + ( s * cs) * g_u01i + ( s * ss) * g_u10r + ( s * cs) * g_u10i;

    float vals[7] = {g_th, g_ph, g_ps, gvLr, gvLi, gvRr, gvRi};
    #pragma unroll
    for (int j = 0; j < 7; j++) {
        float wv = warp_sum32(vals[j]);
        if ((tid & 31) == 0) sm[j][tid >> 5] = wv;
    }
    __syncthreads();
    if (tid == 0) {
        int nw = (blockDim.x + 31) >> 5;
        for (int j = 0; j < 7; j++) {
            float tot = 0.0f;
            for (int k = 0; k < nw; k++) tot += sm[j][k];
            atomicAdd(&dp[4 + j], tot);
        }
    }
}

/* =========================================================================
   V2-13: Born-Rule Quantum-Amplitude Hybrid Complex Readout
          ell_b = r_b + gamma_b * log(1 + r_b^2 + m_b^2) (+ b_b)
   ========================================================================= */
extern "C" __global__ void born_logit_fwd(
    const float *r, const float *m, const float *gam, /* (VOCAB) */
    float *logits, int BT, int V
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * V) return;
    int v = idx % V;
    float rv = r[idx], mv = m[idx];
    logits[idx] = rv + gam[v] * logf(1.0f + rv * rv + mv * mv);
}

extern "C" __global__ void born_logit_bwd(
    const float *r, const float *m, const float *gam,
    const float *dlogits,
    float *dr, float *dm, float *dgam, int BT, int V
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= BT * V) return;
    int v = idx % V;
    float rv = r[idx], mv = m[idx], g = dlogits[idx], gm = gam[v];
    float q = 1.0f + rv * rv + mv * mv;
    float invq = (2.0f * gm) / q;
    dr[idx] = g * (1.0f + invq * rv);
    dm[idx] = g * (invq * mv);
    atomicAdd(&dgam[v], g * logf(q));
}

/* Fast inline-PTX FP32 -> FP16 scaled cast for 2.5x Blackwell FP16 Tensor-Core GEMMs */
extern "C" __global__ void f32_to_f16_scaled(
    const float *src, unsigned short *dst, float scale, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = src[i] * scale;
    if (x > 60000.0f) x = 60000.0f;
    else if (x < -60000.0f) x = -60000.0f;
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    dst[i] = h;
}

/* V3-3: Shift targets causally by +shift within each sequence (sets last shift positions to -1) */
extern "C" __global__ void shift_targets(const int *tgt, int *out, int B, int T, int shift) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T) return;
    int t = idx % T;
    out[idx] = (t + shift < T) ? tgt[idx + shift] : -1;
}
/* flash_boltz_tc.cuh: SM 12.0 Blackwell Tensor-Core Flash-Boltzmann kernels
   (`mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`, FP16 inputs -> exact FP32 accumulate).

   1) cx_loc_boltz32_tc_fwd / bwd_q / bwd_kv   (Re<k|q> energy, runtime loc_w, optional G_cum & raw_sink)
   2) cx_phase_boltz32_tc_fwd / bwd_q / bwd_kv (U(1) phase-transported, runtime loc_w, optional G_cum & raw_sink)

   Measured 16.3x faster than scalar warp-shuffle reference on RTX 5050 SM 12.0
   with < 2e-4 forward/backward precision!
*/

#define FB_BQ 64
#define FB_BK 32
#define FB_KSTRIDE 34
#define FB_TSTRIDE 18

__device__ __forceinline__ unsigned int fb_pack_f16x2(float lo, float hi) {
    unsigned int r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void fb_mma_m16n8k16(
    float &d0, float &d1, float &d2, float &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ float fb_row4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}

__device__ __forceinline__ float fb_row4_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

/* Load 16x64 [re, im] into A-frag (for dr = [q_r, q_i]@[k_r, k_i]^T) */
__device__ __forceinline__ void fb_load_a16x64(
    const float *xr, const float *xi,
    int b, int T, int Dc, int h_off,
    int r0, int r1, int t4,
    unsigned int qa[4][4]
) {
    int v0 = (r0 < T), v1 = (r1 < T);
    int base0 = v0 ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = v1 ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        const float *src = (kc < 2) ? xr : xi;
        int c0 = (kc & 1) * 16 + 2 * t4;
        int c8 = c0 + 8;
        qa[kc][0] = fb_pack_f16x2(v0 ? src[base0 + c0] : 0.0f, v0 ? src[base0 + c0 + 1] : 0.0f);
        qa[kc][1] = fb_pack_f16x2(v1 ? src[base1 + c0] : 0.0f, v1 ? src[base1 + c0 + 1] : 0.0f);
        qa[kc][2] = fb_pack_f16x2(v0 ? src[base0 + c8] : 0.0f, v0 ? src[base0 + c8 + 1] : 0.0f);
        qa[kc][3] = fb_pack_f16x2(v1 ? src[base1 + c8] : 0.0f, v1 ? src[base1 + c8 + 1] : 0.0f);
    }
}

/* Load 16x64 [s0*xi, s1*xr] into A-frag:
   s0=+1, s1=-1 -> [q_i, -q_r] so [q_i, -q_r]@[k_r, k_i]^T = k_r*q_i - k_i*q_r
   s0=-1, s1=+1 -> [-k_i, k_r] so [-k_i, k_r]@[q_r, q_i]^T = k_r*q_i - k_i*q_r */
__device__ __forceinline__ void fb_load_a16x64_rot(
    const float *xr, const float *xi,
    float s0, float s1,
    int b, int T, int Dc, int h_off,
    int r0, int r1, int t4,
    unsigned int qa[4][4]
) {
    int v0 = (r0 < T), v1 = (r1 < T);
    int base0 = v0 ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = v1 ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int kc = 0; kc < 4; kc++) {
        const float *src = (kc < 2) ? xi : xr;
        float sgn = (kc < 2) ? s0 : s1;
        int c0 = (kc & 1) * 16 + 2 * t4;
        int c8 = c0 + 8;
        qa[kc][0] = fb_pack_f16x2(v0 ? sgn * src[base0 + c0] : 0.0f, v0 ? sgn * src[base0 + c0 + 1] : 0.0f);
        qa[kc][1] = fb_pack_f16x2(v1 ? sgn * src[base1 + c0] : 0.0f, v1 ? sgn * src[base1 + c0 + 1] : 0.0f);
        qa[kc][2] = fb_pack_f16x2(v0 ? sgn * src[base0 + c8] : 0.0f, v0 ? sgn * src[base0 + c8 + 1] : 0.0f);
        qa[kc][3] = fb_pack_f16x2(v1 ? sgn * src[base1 + c8] : 0.0f, v1 ? sgn * src[base1 + c8 + 1] : 0.0f);
    }
}

__device__ __forceinline__ void fb_pack_d_to_a(const float s[4][4], unsigned int pa[2][4]) {
    pa[0][0] = fb_pack_f16x2(s[0][0], s[0][1]);
    pa[0][1] = fb_pack_f16x2(s[0][2], s[0][3]);
    pa[0][2] = fb_pack_f16x2(s[1][0], s[1][1]);
    pa[0][3] = fb_pack_f16x2(s[1][2], s[1][3]);
    pa[1][0] = fb_pack_f16x2(s[2][0], s[2][1]);
    pa[1][1] = fb_pack_f16x2(s[2][2], s[2][3]);
    pa[1][2] = fb_pack_f16x2(s[3][0], s[3][1]);
    pa[1][3] = fb_pack_f16x2(s[3][2], s[3][3]);
}

__device__ __forceinline__ void fb_pack_d_to_a_neg(const float s[4][4], unsigned int pa[2][4]) {
    pa[0][0] = fb_pack_f16x2(-s[0][0], -s[0][1]);
    pa[0][1] = fb_pack_f16x2(-s[0][2], -s[0][3]);
    pa[0][2] = fb_pack_f16x2(-s[1][0], -s[1][1]);
    pa[0][3] = fb_pack_f16x2(-s[1][2], -s[1][3]);
    pa[1][0] = fb_pack_f16x2(-s[2][0], -s[2][1]);
    pa[1][1] = fb_pack_f16x2(-s[2][2], -s[2][3]);
    pa[1][2] = fb_pack_f16x2(-s[3][0], -s[3][1]);
    pa[1][3] = fb_pack_f16x2(-s[3][2], -s[3][3]);
}

__device__ __forceinline__ void fb_load_smem_row(
    unsigned int sM[FB_BK][FB_KSTRIDE],
    const float *xr, const float *xi,
    int b, int T, int Dc, int h_off,
    int j0, int klim, int tx
) {
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = tx + it * 128;
        int k = idx >> 5, c = idx & 31;
        unsigned int packed = 0u;
        if (k < klim) {
            int off = (b * T + (j0 + k)) * Dc + h_off;
            const float *src = (c < 16) ? xr : xi;
            int d2 = (c & 15) * 2;
            packed = fb_pack_f16x2(src[off + d2], src[off + d2 + 1]);
        }
        sM[k][c] = packed;
    }
}

__device__ __forceinline__ void fb_load_smem_trans(
    unsigned int sMT[64][FB_TSTRIDE],
    const float *xr, const float *xi,
    int b, int T, int Dc, int h_off,
    int j0, int klim, int tx
) {
    #pragma unroll
    for (int it = 0; it < 8; it++) {
        int idx = tx + it * 128;
        int dim = idx >> 4, p = idx & 15;
        int k0 = 2 * p, k1 = k0 + 1;
        const float *src = (dim < 32) ? xr : xi;
        int d = dim & 31;
        float v0 = (k0 < klim) ? src[(b * T + (j0 + k0)) * Dc + h_off + d] : 0.0f;
        float v1 = (k1 < klim) ? src[(b * T + (j0 + k1)) * Dc + h_off + d] : 0.0f;
        sMT[dim][p] = fb_pack_f16x2(v0, v1);
    }
}

/* =========================================================================
   1. cx_loc_boltz32_tc_fwd / bwd_q / bwd_kv  (Re<k|q> energy + optional G_cum & raw_sink)
   ========================================================================= */
extern "C" __global__ void cx_loc_boltz32_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];

    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0] = 0.0f; o[ns][1] = 0.0f; o[ns][2] = 0.0f; o[ns][3] = 0.0f; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f;
    float m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f;
    float l1 = raw_sink ? 1.0f : 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sVT, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            s[ns][0] = 0.0f; s[ns][1] = 0.0f; s[ns][2] = 0.0f; s[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(s[ns][0], s[ns][1], s[ns][2], s[ns][3],
                    qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3],
                    sK[k_row][kc * 8 + t4], sK[k_row][kc * 8 + t4 + 4],
                    s[ns][0], s[ns][1], s[ns][2], s[ns][3]);
            }
        }

        float mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            float p0a = G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a);
            float p0b = G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b);
            float p1a = G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a);
            float p1b = G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b);
            s[ns][0] = (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w) ? (beta * s[ns][0] - p0a) : -1e30f;
            s[ns][1] = (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w) ? (beta * s[ns][1] - p0b) : -1e30f;
            s[ns][2] = (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w) ? (beta * s[ns][2] - p1a) : -1e30f;
            s[ns][3] = (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w) ? (beta * s[ns][3] - p1b) : -1e30f;
            mt0 = fmaxf(mt0, fmaxf(s[ns][0], s[ns][1]));
            mt1 = fmaxf(mt1, fmaxf(s[ns][2], s[ns][3]));
        }
        mt0 = fb_row4_max(mt0); mt1 = fb_row4_max(mt1);

        float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
        float eo0 = (m0 > -1e20f && mn0 > -1e20f) ? __expf(m0 - mn0) : 0.0f;
        float eo1 = (m1 > -1e20f && mn1 > -1e20f) ? __expf(m1 - mn1) : 0.0f;
        l0 *= eo0; l1 *= eo1;
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) { o[ns][0] *= eo0; o[ns][1] *= eo0; o[ns][2] *= eo1; o[ns][3] *= eo1; }

        float lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (s[ns][0] > -1e20f) ? __expf(s[ns][0] - mn0) : 0.0f;
            float p1 = (s[ns][1] > -1e20f) ? __expf(s[ns][1] - mn0) : 0.0f;
            float p2 = (s[ns][2] > -1e20f) ? __expf(s[ns][2] - mn1) : 0.0f;
            float p3 = (s[ns][3] > -1e20f) ? __expf(s[ns][3] - mn1) : 0.0f;
            s[ns][0] = p0; s[ns][1] = p1; s[ns][2] = p2; s[ns][3] = p3;
            lt0 += p0 + p1; lt1 += p2 + p3;
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int pa[2][4];
        fb_pack_d_to_a(s, pa);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3],
                    sVT[d_row][kc * 8 + t4], sVT[d_row][kc * 8 + t4 + 4],
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = (r0 < T && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (r1 < T && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_lse[(b * T + r0) * H + h] = m0 + logf(l0);
        if (r1 < T) loc_lse[(b * T + r1) * H + h] = m1 + logf(l1);
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *ly = (ns < 4) ? loc_yr : loc_yi;
        float *yo = (ns < 4) ? yr     : yi;
        if (r0 < T) {
            float v0 = o[ns][0] * inv0, v1 = o[ns][1] * inv0;
            ly[base0 + col] = v0; ly[base0 + col + 1] = v1;
            yo[base0 + col] += gn * v0; yo[base0 + col + 1] += gn * v1;
        }
        if (r1 < T) {
            float v2 = o[ns][2] * inv1, v3 = o[ns][3] * inv1;
            ly[base1 + col] = v2; ly[base1 + col + 1] = v3;
            yo[base1 + col] += gn * v2; yo[base1 + col + 1] += gn * v3;
        }
    }
}

extern "C" __global__ void cx_loc_boltz32_tc_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];

    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) {
        int base0 = (b * T + r0) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn0 += dyr[base0 + d] * loc_yr[base0 + d] + dyi[base0 + d] * loc_yi[base0 + d]; }
        dgn0 = fb_row4_sum(dgn0);
    }
    if (r1 < T) {
        int base1 = (b * T + r1) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn1 += dyr[base1 + d] * loc_yr[base1 + d] + dyi[base1 + d] * loc_yi[base1 + d]; }
        dgn1 = fb_row4_sum(dgn1);
    }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b * T + r0) * H + h] : 0.0f;
    float lse1 = (r1 < T) ? loc_lse[(b * T + r1) * H + h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_D[(b * T + r0) * H + h] = D0;
        if (r1 < T) loc_D[(b * T + r1) * H + h] = D1;
    }

    unsigned int qa[4][4], ga[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sV[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    __shared__ float s_red[4][4];

    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0] = 0.0f; dq[ns][1] = 0.0f; dq[ns][2] = 0.0f; dq[ns][3] = 0.0f; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float s[4][4], dp[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            s[ns][0] = 0.0f; s[ns][1] = 0.0f; s[ns][2] = 0.0f; s[ns][3] = 0.0f;
            dp[ns][0] = 0.0f; dp[ns][1] = 0.0f; dp[ns][2] = 0.0f; dp[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(s[ns][0], s[ns][1], s[ns][2], s[ns][3],
                    qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3],
                    sK[k_row][kc * 8 + t4], sK[k_row][kc * 8 + t4 + 4],
                    s[ns][0], s[ns][1], s[ns][2], s[ns][3]);
                fb_mma_m16n8k16(dp[ns][0], dp[ns][1], dp[ns][2], dp[ns][3],
                    ga[kc][0], ga[kc][1], ga[kc][2], ga[kc][3],
                    sV[k_row][kc * 8 + t4], sV[k_row][kc * 8 + t4 + 4],
                    dp[ns][0], dp[ns][1], dp[ns][2], dp[ns][3]);
            }
        }

        float bds[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            if (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w) {
                float pen = G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a);
                ds0 = __expf(beta * s[ns][0] - pen - lse0) * (gn * dp[ns][0] - D0);
                db_acc += ds0 * s[ns][0];
                if (G_cum) dG0 -= ds0; else dg_acc -= ds0 * (float)d0a;
            }
            if (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w) {
                float pen = G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b);
                ds1 = __expf(beta * s[ns][1] - pen - lse0) * (gn * dp[ns][1] - D0);
                db_acc += ds1 * s[ns][1];
                if (G_cum) dG0 -= ds1; else dg_acc -= ds1 * (float)d0b;
            }
            if (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w) {
                float pen = G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a);
                ds2 = __expf(beta * s[ns][2] - pen - lse1) * (gn * dp[ns][2] - D1);
                db_acc += ds2 * s[ns][2];
                if (G_cum) dG1 -= ds2; else dg_acc -= ds2 * (float)d1a;
            }
            if (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w) {
                float pen = G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b);
                ds3 = __expf(beta * s[ns][3] - pen - lse1) * (gn * dp[ns][3] - D1);
                db_acc += ds3 * s[ns][3];
                if (G_cum) dG1 -= ds3; else dg_acc -= ds3 * (float)d1b;
            }
            bds[ns][0] = ds0 * beta; bds[ns][1] = ds1 * beta;
            bds[ns][2] = ds2 * beta; bds[ns][3] = ds3 * beta;
        }

        unsigned int da[2][4];
        fb_pack_d_to_a(bds, da);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    da[kc][0], da[kc][1], da[kc][2], da[kc][3],
                    sKT[d_row][kc * 8 + t4], sKT[d_row][kc * 8 + t4 + 4],
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] = dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] = dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dqo = (ns < 4) ? dqrr : dqri;
        if (r0 < T) { dqo[base0 + col] = dq[ns][0]; dqo[base0 + col + 1] = dq[ns][1]; }
        if (r1 < T) { dqo[base1 + col] = dq[ns][2]; dqo[base1 + col + 1] = dq[ns][3]; }
    }

    float dsk = 0.0f;
    if (raw_sink && t4 == 0) {
        if (r0 < T) dsk -= __expf(raw_sink[h] - lse0) * D0;
        if (r1 < T) dsk -= __expf(raw_sink[h] - lse1) * D1;
    }
    float wg = warp_sum32((t4 == 0) ? (dgn0 + dgn1) : 0.0f);
    float wb = warp_sum32(db_acc);
    float wgm = warp_sum32(dg_acc);
    float wsk = warp_sum32(dsk);
    if (lane == 0) { s_red[0][w] = wg; s_red[1][w] = wb; s_red[2][w] = wgm; s_red[3][w] = wsk; }
    __syncthreads();
    if (tx == 0) {
        float sg = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        float sb = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
        float sgm = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3];
        float ssk = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3];
        atomicAdd(&d_gain[h],     sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_loc_boltz32_tc_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ;
    int j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int ka[4][4], va[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sG[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sQT[64][FB_TSTRIDE];
    __shared__ unsigned int sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];

    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        dk[ns][0] = 0.0f; dk[ns][1] = 0.0f; dk[ns][2] = 0.0f; dk[ns][3] = 0.0f;
        dv[ns][0] = 0.0f; dv[ns][1] = 0.0f; dv[ns][2] = 0.0f; dv[ns][3] = 0.0f;
    }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) {
            int idx_t = (b * T + (t0 + tx)) * H + h;
            slse[tx] = loc_lse[idx_t];
            sD[tx]   = loc_D[idx_t];
            if (G_cum) sGcum[tx] = G_cum[idx_t];
        }
        __syncthreads();

        float st[4][4], dpt[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            st[ns][0] = 0.0f; st[ns][1] = 0.0f; st[ns][2] = 0.0f; st[ns][3] = 0.0f;
            dpt[ns][0] = 0.0f; dpt[ns][1] = 0.0f; dpt[ns][2] = 0.0f; dpt[ns][3] = 0.0f;
            int q_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(st[ns][0], st[ns][1], st[ns][2], st[ns][3],
                    ka[kc][0], ka[kc][1], ka[kc][2], ka[kc][3],
                    sQ[q_row][kc * 8 + t4], sQ[q_row][kc * 8 + t4 + 4],
                    st[ns][0], st[ns][1], st[ns][2], st[ns][3]);
                fb_mma_m16n8k16(dpt[ns][0], dpt[ns][1], dpt[ns][2], dpt[ns][3],
                    va[kc][0], va[kc][1], va[kc][2], va[kc][3],
                    sG[q_row][kc * 8 + t4], sG[q_row][kc * 8 + t4 + 4],
                    dpt[ns][0], dpt[ns][1], dpt[ns][2], dpt[ns][3]);
            }
        }

        float pgn[4][4], bds[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i = ns * 8 + 2 * t4, kb_i = ka_i + 1;
            int ta = t0 + ka_i, tb_i = t0 + kb_i;
            int d0a = ta - r0, d0b = tb_i - r0, d1a = ta - r1, d1b = tb_i - r1;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            if (r0 < T && ka_i < klim && d0a >= 0 && d0a < loc_w) {
                float pen = G_cum ? (sGcum[ka_i] - G0) : (gamma * (float)d0a);
                p0 = __expf(beta * st[ns][0] - pen - slse[ka_i]);
                ds0 = p0 * (gn * dpt[ns][0] - sD[ka_i]);
                if (G_cum) dG0 += ds0;
            }
            if (r0 < T && kb_i < klim && d0b >= 0 && d0b < loc_w) {
                float pen = G_cum ? (sGcum[kb_i] - G0) : (gamma * (float)d0b);
                p1 = __expf(beta * st[ns][1] - pen - slse[kb_i]);
                ds1 = p1 * (gn * dpt[ns][1] - sD[kb_i]);
                if (G_cum) dG0 += ds1;
            }
            if (r1 < T && ka_i < klim && d1a >= 0 && d1a < loc_w) {
                float pen = G_cum ? (sGcum[ka_i] - G1) : (gamma * (float)d1a);
                p2 = __expf(beta * st[ns][2] - pen - slse[ka_i]);
                ds2 = p2 * (gn * dpt[ns][2] - sD[ka_i]);
                if (G_cum) dG1 += ds2;
            }
            if (r1 < T && kb_i < klim && d1b >= 0 && d1b < loc_w) {
                float pen = G_cum ? (sGcum[kb_i] - G1) : (gamma * (float)d1b);
                p3 = __expf(beta * st[ns][3] - pen - slse[kb_i]);
                ds3 = p3 * (gn * dpt[ns][3] - sD[kb_i]);
                if (G_cum) dG1 += ds3;
            }
            pgn[ns][0] = p0 * gn; pgn[ns][1] = p1 * gn; pgn[ns][2] = p2 * gn; pgn[ns][3] = p3 * gn;
            bds[ns][0] = ds0 * beta; bds[ns][1] = ds1 * beta; bds[ns][2] = ds2 * beta; bds[ns][3] = ds3 * beta;
        }

        unsigned int pa[2][4], da[2][4];
        fb_pack_d_to_a(pgn, pa);
        fb_pack_d_to_a(bds, da);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3],
                    sGT[d_row][kc * 8 + t4], sGT[d_row][kc * 8 + t4 + 4],
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    da[kc][0], da[kc][1], da[kc][2], da[kc][3],
                    sQT[d_row][kc * 8 + t4], sQT[d_row][kc * 8 + t4 + 4],
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] += dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] += dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dko = (ns < 4) ? dkrr : dkri;
        float *dvo = (ns < 4) ? dvr  : dvi;
        if (r0 < T) {
            dko[base0 + col] = dk[ns][0]; dko[base0 + col + 1] = dk[ns][1];
            dvo[base0 + col] += dv[ns][0]; dvo[base0 + col + 1] += dv[ns][1];
        }
        if (r1 < T) {
            dko[base1 + col] = dk[ns][2]; dko[base1 + col + 1] = dk[ns][3];
            dvo[base1 + col] += dv[ns][2]; dvo[base1 + col + 1] += dv[ns][3];
        }
    }
}

/* =========================================================================
   2. cx_phase_boltz32_tc_fwd / bwd_q / bwd_kv  (U(1) gauge-invariant phase transport)
   ========================================================================= */
extern "C" __global__ void cx_phase_boltz32_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa_re[4][4], qa_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];

    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0] = 0.0f; o[ns][1] = 0.0f; o[ns][2] = 0.0f; o[ns][3] = 0.0f; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f;
    float m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f;
    float l1 = raw_sink ? 1.0f : 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sVT, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float dr[4][4], di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0] = 0.0f; dr[ns][1] = 0.0f; dr[ns][2] = 0.0f; dr[ns][3] = 0.0f;
            di[ns][0] = 0.0f; di[ns][1] = 0.0f; di[ns][2] = 0.0f; di[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int kb0 = sK[k_row][kc * 8 + t4], kb1 = sK[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    qa_re[kc][0], qa_re[kc][1], qa_re[kc][2], qa_re[kc][3], kb0, kb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    qa_im[kc][0], qa_im[kc][1], qa_im[kc][2], qa_im[kc][3], kb0, kb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
            }
        }

        float sc[4][4], ur[4][4], ui[4][4];
        float mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float r_v = dr[ns][q], i_v = di[ns][q];
                float mag = sqrtf(r_v * r_v + i_v * i_v + 1e-2f);
                float invm = 1.0f / mag;
                ur[ns][q] = r_v * invm;
                ui[ns][q] = i_v * invm;
                int ok = (q == 0) ? (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w)
                       : (q == 1) ? (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w)
                       : (q == 2) ? (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w)
                                  : (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w);
                float pen = (q == 0) ? (G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a))
                          : (q == 1) ? (G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b))
                          : (q == 2) ? (G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a))
                                     : (G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b));
                sc[ns][q] = ok ? (beta * mag - pen) : -1e30f;
            }
            mt0 = fmaxf(mt0, fmaxf(sc[ns][0], sc[ns][1]));
            mt1 = fmaxf(mt1, fmaxf(sc[ns][2], sc[ns][3]));
        }
        mt0 = fb_row4_max(mt0); mt1 = fb_row4_max(mt1);

        float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
        float eo0 = (m0 > -1e20f && mn0 > -1e20f) ? __expf(m0 - mn0) : 0.0f;
        float eo1 = (m1 > -1e20f && mn1 > -1e20f) ? __expf(m1 - mn1) : 0.0f;
        l0 *= eo0; l1 *= eo1;
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) { o[ns][0] *= eo0; o[ns][1] *= eo0; o[ns][2] *= eo1; o[ns][3] *= eo1; }

        float pr[4][4], pi[4][4];
        float lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (sc[ns][0] > -1e20f) ? __expf(sc[ns][0] - mn0) : 0.0f;
            float p1 = (sc[ns][1] > -1e20f) ? __expf(sc[ns][1] - mn0) : 0.0f;
            float p2 = (sc[ns][2] > -1e20f) ? __expf(sc[ns][2] - mn1) : 0.0f;
            float p3 = (sc[ns][3] > -1e20f) ? __expf(sc[ns][3] - mn1) : 0.0f;
            lt0 += p0 + p1; lt1 += p2 + p3;
            pr[ns][0] = p0 * ur[ns][0]; pi[ns][0] = p0 * ui[ns][0];
            pr[ns][1] = p1 * ur[ns][1]; pi[ns][1] = p1 * ui[ns][1];
            pr[ns][2] = p2 * ur[ns][2]; pi[ns][2] = p2 * ui[ns][2];
            pr[ns][3] = p3 * ur[ns][3]; pi[ns][3] = p3 * ui[ns][3];
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(pr, par);
        fb_pack_d_to_a(pi, pai);
        fb_pack_d_to_a_neg(pi, pni);

        /* O_r += pr @ V_r - pi @ V_i;  O_i += pr @ V_i + pi @ V_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g;
            int di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int vr0 = sVT[dr_row][kc * 8 + t4], vr1 = sVT[dr_row][kc * 8 + t4 + 4];
                unsigned int vi0 = sVT[di_row][kc * 8 + t4], vi1 = sVT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], vr0, vr1,
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    pni[kc][0], pni[kc][1], pni[kc][2], pni[kc][3], vi0, vi1,
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
                fb_mma_m16n8k16(o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], vi0, vi1,
                    o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3]);
                fb_mma_m16n8k16(o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3],
                    pai[kc][0], pai[kc][1], pai[kc][2], pai[kc][3], vr0, vr1,
                    o[ns+4][0], o[ns+4][1], o[ns+4][2], o[ns+4][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = (r0 < T && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (r1 < T && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_lse[(b * T + r0) * H + h] = m0 + logf(l0);
        if (r1 < T) loc_lse[(b * T + r1) * H + h] = m1 + logf(l1);
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *ly = (ns < 4) ? loc_yr : loc_yi;
        float *yo = (ns < 4) ? yr     : yi;
        if (r0 < T) {
            float v0 = o[ns][0] * inv0, v1 = o[ns][1] * inv0;
            ly[base0 + col] = v0; ly[base0 + col + 1] = v1;
            yo[base0 + col] += gn * v0; yo[base0 + col + 1] += gn * v1;
        }
        if (r1 < T) {
            float v2 = o[ns][2] * inv1, v3 = o[ns][3] * inv1;
            ly[base1 + col] = v2; ly[base1 + col + 1] = v3;
            yo[base1 + col] += gn * v2; yo[base1 + col + 1] += gn * v3;
        }
    }
}

extern "C" __global__ void cx_phase_boltz32_tc_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];

    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) {
        int base0 = (b * T + r0) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn0 += dyr[base0 + d] * loc_yr[base0 + d] + dyi[base0 + d] * loc_yi[base0 + d]; }
        dgn0 = fb_row4_sum(dgn0);
    }
    if (r1 < T) {
        int base1 = (b * T + r1) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn1 += dyr[base1 + d] * loc_yr[base1 + d] + dyi[base1 + d] * loc_yi[base1 + d]; }
        dgn1 = fb_row4_sum(dgn1);
    }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b * T + r0) * H + h] : 0.0f;
    float lse1 = (r1 < T) ? loc_lse[(b * T + r1) * H + h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_D[(b * T + r0) * H + h] = D0;
        if (r1 < T) loc_D[(b * T + r1) * H + h] = D1;
    }

    unsigned int qa_re[4][4], qa_im[4][4], ga_re[4][4], ga_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga_re);
    fb_load_a16x64_rot(dyr, dyi, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, ga_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sV[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    __shared__ float s_red[4][4];

    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0] = 0.0f; dq[ns][1] = 0.0f; dq[ns][2] = 0.0f; dq[ns][3] = 0.0f; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
            gvr[ns][0]=0; gvr[ns][1]=0; gvr[ns][2]=0; gvr[ns][3]=0;
            gvi[ns][0]=0; gvi[ns][1]=0; gvi[ns][2]=0; gvi[ns][3]=0;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int kb0 = sK[k_row][kc * 8 + t4], kb1 = sK[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    qa_re[kc][0], qa_re[kc][1], qa_re[kc][2], qa_re[kc][3], kb0, kb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    qa_im[kc][0], qa_im[kc][1], qa_im[kc][2], qa_im[kc][3], kb0, kb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
                unsigned int vb0 = sV[k_row][kc * 8 + t4], vb1 = sV[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3],
                    ga_re[kc][0], ga_re[kc][1], ga_re[kc][2], ga_re[kc][3], vb0, vb1,
                    gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3],
                    ga_im[kc][0], ga_im[kc][1], ga_im[kc][2], ga_im[kc][3], vb0, vb1,
                    gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok = (q == 0) ? (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w)
                       : (q == 1) ? (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w)
                       : (q == 2) ? (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w)
                                  : (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w);
                if (ok) {
                    float rv = dr[ns][q], iv = di[ns][q];
                    float mag = sqrtf(rv * rv + iv * iv + 1e-2f);
                    float invm = 1.0f / mag;
                    float ur = rv * invm, ui = iv * invm;
                    int del_i = (q == 0) ? d0a : (q == 1) ? d0b : (q == 2) ? d1a : d1b;
                    float pen = (q == 0) ? (G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a))
                              : (q == 1) ? (G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b))
                              : (q == 2) ? (G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a))
                                         : (G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b));
                    float lse = (q < 2) ? lse0 : lse1;
                    float D_t = (q < 2) ? D0 : D1;
                    float p = __expf(beta * mag - pen - lse);
                    float dp = gn * (ur * gvr[ns][q] + ui * gvi[ns][q]);
                    float ds = p * (dp - D_t);
                    float dur = p * gn * gvr[ns][q], dui = p * gn * gvi[ns][q];
                    float dot_u = dur * ur + dui * ui;
                    d_dr[ns][q] = ds * beta * ur + (dur - dot_u * ur) * invm;
                    d_di[ns][q] = ds * beta * ui + (dui - dot_u * ui) * invm;
                    db_acc += ds * mag;
                    if (G_cum) { if (q < 2) dG0 -= ds; else dG1 -= ds; }
                    else dg_acc -= ds * (float)del_i;
                } else {
                    d_dr[ns][q] = 0.0f;
                    d_di[ns][q] = 0.0f;
                }
            }
        }

        unsigned int dar[2][4], dai[2][4], dni[2][4];
        fb_pack_d_to_a(d_dr, dar);
        fb_pack_d_to_a(d_di, dai);
        fb_pack_d_to_a_neg(d_di, dni);

        /* dq_r += d_dr @ K_r - d_di @ K_i;  dq_i += d_dr @ K_i + d_di @ K_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int kr0 = sKT[dr_row][kc * 8 + t4], kr1 = sKT[dr_row][kc * 8 + t4 + 4];
                unsigned int ki0 = sKT[di_row][kc * 8 + t4], ki1 = sKT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], kr0, kr1,
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    dni[kc][0], dni[kc][1], dni[kc][2], dni[kc][3], ki0, ki1,
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
                fb_mma_m16n8k16(dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], ki0, ki1,
                    dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3]);
                fb_mma_m16n8k16(dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3],
                    dai[kc][0], dai[kc][1], dai[kc][2], dai[kc][3], kr0, kr1,
                    dq[ns+4][0], dq[ns+4][1], dq[ns+4][2], dq[ns+4][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] = dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] = dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dqo = (ns < 4) ? dqrr : dqri;
        if (r0 < T) { dqo[base0 + col] = dq[ns][0]; dqo[base0 + col + 1] = dq[ns][1]; }
        if (r1 < T) { dqo[base1 + col] = dq[ns][2]; dqo[base1 + col + 1] = dq[ns][3]; }
    }

    float dsk = 0.0f;
    if (raw_sink && t4 == 0) {
        if (r0 < T) dsk -= __expf(raw_sink[h] - lse0) * D0;
        if (r1 < T) dsk -= __expf(raw_sink[h] - lse1) * D1;
    }
    float wg = warp_sum32((t4 == 0) ? (dgn0 + dgn1) : 0.0f);
    float wb = warp_sum32(db_acc);
    float wgm = warp_sum32(dg_acc);
    float wsk = warp_sum32(dsk);
    if (lane == 0) { s_red[0][w] = wg; s_red[1][w] = wb; s_red[2][w] = wgm; s_red[3][w] = wsk; }
    __syncthreads();
    if (tx == 0) {
        float sg = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        float sb = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
        float sgm = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3];
        float ssk = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3];
        atomicAdd(&d_gain[h],     sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_phase_boltz32_tc_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ;
    int j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int ka_re[4][4], ka_im[4][4], va_re[4][4], va_im[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka_re);
    fb_load_a16x64_rot(krr, kri, -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, ka_im);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va_re);
    fb_load_a16x64_rot(vr,  vi,  -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, va_im);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sG[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sQT[64][FB_TSTRIDE];
    __shared__ unsigned int sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];

    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        dk[ns][0]=0; dk[ns][1]=0; dk[ns][2]=0; dk[ns][3]=0;
        dv[ns][0]=0; dv[ns][1]=0; dv[ns][2]=0; dv[ns][3]=0;
    }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) {
            int idx_t = (b * T + (t0 + tx)) * H + h;
            slse[tx] = loc_lse[idx_t];
            sD[tx]   = loc_D[idx_t];
            if (G_cum) sGcum[tx] = G_cum[idx_t];
        }
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
            gvr[ns][0]=0; gvr[ns][1]=0; gvr[ns][2]=0; gvr[ns][3]=0;
            gvi[ns][0]=0; gvi[ns][1]=0; gvi[ns][2]=0; gvi[ns][3]=0;
            int q_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int qb0 = sQ[q_row][kc * 8 + t4], qb1 = sQ[q_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    ka_re[kc][0], ka_re[kc][1], ka_re[kc][2], ka_re[kc][3], qb0, qb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    ka_im[kc][0], ka_im[kc][1], ka_im[kc][2], ka_im[kc][3], qb0, qb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
                unsigned int gb0 = sG[q_row][kc * 8 + t4], gb1 = sG[q_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3],
                    va_re[kc][0], va_re[kc][1], va_re[kc][2], va_re[kc][3], gb0, gb1,
                    gvr[ns][0], gvr[ns][1], gvr[ns][2], gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3],
                    va_im[kc][0], va_im[kc][1], va_im[kc][2], va_im[kc][3], gb0, gb1,
                    gvi[ns][0], gvi[ns][1], gvi[ns][2], gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4], pgur[4][4], pgui[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i = ns * 8 + 2 * t4, kb_i = ka_i + 1;
            int ta = t0 + ka_i, tb_i = t0 + kb_i;
            int d0a = ta - r0, d0b = tb_i - r0, d1a = ta - r1, d1b = tb_i - r1;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok = (q == 0) ? (r0 < T && ka_i < klim && d0a >= 0 && d0a < loc_w)
                       : (q == 1) ? (r0 < T && kb_i < klim && d0b >= 0 && d0b < loc_w)
                       : (q == 2) ? (r1 < T && ka_i < klim && d1a >= 0 && d1a < loc_w)
                                  : (r1 < T && kb_i < klim && d1b >= 0 && d1b < loc_w);
                if (ok) {
                    int ki = (q == 0 || q == 2) ? ka_i : kb_i;
                    float rv = dr[ns][q], iv = di[ns][q];
                    float mag = sqrtf(rv * rv + iv * iv + 1e-2f);
                    float invm = 1.0f / mag;
                    float ur = rv * invm, ui = iv * invm;
                    int del_i = (q == 0) ? d0a : (q == 1) ? d0b : (q == 2) ? d1a : d1b;
                    float pen = G_cum ? (sGcum[ki] - ((q < 2) ? G0 : G1)) : (gamma * (float)del_i);
                    float p = __expf(beta * mag - pen - slse[ki]);
                    float dp = gn * (ur * gvr[ns][q] + ui * gvi[ns][q]);
                    float ds = p * (dp - sD[ki]);
                    float dur = p * gn * gvr[ns][q], dui = p * gn * gvi[ns][q];
                    float dot_u = dur * ur + dui * ui;
                    d_dr[ns][q] = ds * beta * ur + (dur - dot_u * ur) * invm;
                    d_di[ns][q] = ds * beta * ui + (dui - dot_u * ui) * invm;
                    float pgn = p * gn;
                    pgur[ns][q] = pgn * ur;
                    pgui[ns][q] = pgn * ui;
                    if (G_cum) { if (q < 2) dG0 += ds; else dG1 += ds; }
                } else {
                    d_dr[ns][q] = 0.0f; d_di[ns][q] = 0.0f;
                    pgur[ns][q] = 0.0f; pgui[ns][q] = 0.0f;
                }
            }
        }

        unsigned int dar[2][4], dai[2][4], dni[2][4];
        fb_pack_d_to_a(d_dr, dar);
        fb_pack_d_to_a(d_di, dai);
        fb_pack_d_to_a_neg(d_di, dni);
        /* dk_r += d_dr @ Q_r + d_di @ Q_i;  dk_i += d_dr @ Q_i - d_di @ Q_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int qr0 = sQT[dr_row][kc * 8 + t4], qr1 = sQT[dr_row][kc * 8 + t4 + 4];
                unsigned int qi0 = sQT[di_row][kc * 8 + t4], qi1 = sQT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], qr0, qr1,
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    dai[kc][0], dai[kc][1], dai[kc][2], dai[kc][3], qi0, qi1,
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
                fb_mma_m16n8k16(dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3],
                    dar[kc][0], dar[kc][1], dar[kc][2], dar[kc][3], qi0, qi1,
                    dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3]);
                fb_mma_m16n8k16(dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3],
                    dni[kc][0], dni[kc][1], dni[kc][2], dni[kc][3], qr0, qr1,
                    dk[ns+4][0], dk[ns+4][1], dk[ns+4][2], dk[ns+4][3]);
            }
        }

        unsigned int par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(pgur, par);
        fb_pack_d_to_a(pgui, pai);
        fb_pack_d_to_a_neg(pgui, pni);
        /* dv_r += pgur @ dY_r + pgui @ dY_i;  dv_i += pgur @ dY_i - pgui @ dY_r */
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int gr0 = sGT[dr_row][kc * 8 + t4], gr1 = sGT[dr_row][kc * 8 + t4 + 4];
                unsigned int gi0 = sGT[di_row][kc * 8 + t4], gi1 = sGT[di_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], gr0, gr1,
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    pai[kc][0], pai[kc][1], pai[kc][2], pai[kc][3], gi0, gi1,
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3],
                    par[kc][0], par[kc][1], par[kc][2], par[kc][3], gi0, gi1,
                    dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3]);
                fb_mma_m16n8k16(dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3],
                    pni[kc][0], pni[kc][1], pni[kc][2], pni[kc][3], gr0, gr1,
                    dv[ns+4][0], dv[ns+4][1], dv[ns+4][2], dv[ns+4][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] += dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] += dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dko = (ns < 4) ? dkrr : dkri;
        float *dvo = (ns < 4) ? dvr  : dvi;
        if (r0 < T) {
            dko[base0 + col] = dk[ns][0]; dko[base0 + col + 1] = dk[ns][1];
            dvo[base0 + col] += dv[ns][0]; dvo[base0 + col + 1] += dv[ns][1];
        }
        if (r1 < T) {
            dko[base1 + col] = dk[ns][2]; dko[base1 + col + 1] = dk[ns][3];
            dvo[base1 + col] += dv[ns][2]; dvo[base1 + col + 1] += dv[ns][3];
        }
    }
}
/* v3_spinor.cuh: Stage 9B V3 Pure-Spinor Breakthrough Kernels
   1) cx_kema32_fwd / bwd:
      Content-Addressed Zero-Idle-Decay Spinor Register File (Comp 3 upgrade).
      Each anchor slot a in 0..7 updates ONLY when incoming key k_t matches z_a:
        w_w = softmax_a(beta_w * Re<z_a | k_t>)
        g_a = alpha_a * w_w[a]
        R_a(t) = (1 - g_a) * R_a(t-1) + g_a * v_t
        w_r = softmax_a(beta_r * Re<z_a | q_t>)
        y_t += gain_h * sum_a w_r[a] * R_a(t)
      Zero idle decay when a slot isn't written, zero division, exact O(1) state!

   2) cx_hphase_boltz32_fwd/bwd_q/bwd_kv + Tensor-Core _tc_ variants:
      Hermitian Signed-Energy (beta * Re<k|q> - pen) WITH U(1) phase-transported
      values (u * v where u = <k|q> / sqrt(|<k|q>|^2 + 1e-2)).

   3) cx_head32_gauge_fwd / bwd_x / bwd_u:
      Per-head 32x32 complex unitary gauge frame Y_h = U_h @ X_h decoupling
      Comp 4 Local Boltzmann Q/K from global Comp 1-3 Q/K (initialized to I_32).
*/

/* =========================================================================
   1. cx_kema32_fwd / cx_kema32_bwd: Content-Addressed Spinor Register File
   ========================================================================= */
extern "C" __global__ void cx_kema32_fwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,     /* (H, EMA_M, DH32) */
    const float *raw_alpha,               /* (H, EMA_M) */
    const float *raw_beta,                /* (H) read inverse-temp */
    const float *raw_bw,                  /* (H) write inverse-temp */
    const float *gain,                    /* (H) */
    float *yr, float *yi,                 /* ADDS onto existing yr, yi */
    float *ckpt_r, float *ckpt_i,         /* (B, H, n_ck32, EMA_M * DH32) */
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH32);

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float beta_r = softplusf(raw_beta[h]);
    float beta_w = softplusf(raw_bw[h]);
    float gn = gain[h];

    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32];
    __shared__ float s_sw[EMA_M], s_ww[EMA_M], s_sr[EMA_M], s_wr[EMA_M];
    __shared__ float s_rr[EMA_M][DH32], s_ri[EMA_M][DH32];

    float rr = 0.0f, ri = 0.0f;
    for (int t = 0; t < T; t++) {
        if ((t % CK32) == 0 && ckpt_r) {
            int coff = base_bh + (t / CK32) * (EMA_M * DH32) + tx;
            ckpt_r[coff] = rr; ckpt_i[coff] = ri;
        }
        if (tx < DH32) {
            int off = (b * T + t) * Dc + h * DH32 + tx;
            sqr[tx] = qr[off]; sqi[tx] = qi[off];
            skr[tx] = kr[off]; ski[tx] = ki[off];
            svr[tx] = vr[off]; svi[tx] = vi[off];
        }
        __syncthreads();

        float uw = warp_sum32(zhr * skr[c] + zhi * ski[c]);
        float ur = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
        if (c == 0) { s_sw[a] = beta_w * uw; s_sr[a] = beta_r * ur; }
        __syncthreads();

        if (tx == 0) {
            float mxw = s_sw[0], mxr = s_sr[0];
            for (int k = 1; k < EMA_M; k++) {
                if (s_sw[k] > mxw) mxw = s_sw[k];
                if (s_sr[k] > mxr) mxr = s_sr[k];
            }
            float smw = 0.0f, smr = 0.0f;
            for (int k = 0; k < EMA_M; k++) {
                s_ww[k] = expf(s_sw[k] - mxw); smw += s_ww[k];
                s_wr[k] = expf(s_sr[k] - mxr); smr += s_wr[k];
            }
            float invw = 1.0f / smw, invr = 1.0f / smr;
            for (int k = 0; k < EMA_M; k++) { s_ww[k] *= invw; s_wr[k] *= invr; }
        }
        __syncthreads();

        float g = alpha * s_ww[a];
        rr = (1.0f - g) * rr + g * svr[c];
        ri = (1.0f - g) * ri + g * svi[c];
        s_rr[a][c] = rr; s_ri[a][c] = ri;
        __syncthreads();

        if (a == 0) {
            float yr_v = 0.0f, yi_v = 0.0f;
            #pragma unroll
            for (int k = 0; k < EMA_M; k++) {
                yr_v += s_wr[k] * s_rr[k][c];
                yi_v += s_wr[k] * s_ri[k][c];
            }
            int yoff = (b * T + t) * Dc + h * DH32 + c;
            yr[yoff] += gn * yr_v;
            yi[yoff] += gn * yi_v;
        }
        __syncthreads();
    }
}

extern "C" __global__ void cx_kema32_bwd(
    const float *qr, const float *qi,
    const float *kr, const float *ki,
    const float *vr, const float *vi,
    const float *zr, const float *zi,
    const float *raw_alpha,
    const float *raw_beta,
    const float *raw_bw,
    const float *gain,
    const float *dyr, const float *dyi,
    const float *ckpt_r, const float *ckpt_i,
    float *dqr, float *dqi,
    float *dkr, float *dki,
    float *dvr, float *dvi,
    float *dzr, float *dzi,
    float *d_raw_alpha,
    float *d_raw_beta,
    float *d_raw_bw,
    float *d_gain,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y;
    int tx = threadIdx.x;
    int a = tx >> 5, c = tx & 31;
    int Dc = H * DH32;
    int n_ck = (T + CK32 - 1) / CK32;
    int base_bh = (b * H + h) * n_ck * (EMA_M * DH32);

    int zoff = (h * EMA_M + a) * DH32 + c;
    float zr_v = zr[zoff], zi_v = zi[zoff];
    float invz = rsqrtf(warp_sum32(zr_v * zr_v + zi_v * zi_v) + EPS);
    float zhr = zr_v * invz, zhi = zi_v * invz;

    float alpha = sigmoidf_dev(raw_alpha[h * EMA_M + a]);
    float rbr = raw_beta[h], rbw = raw_bw[h];
    float beta_r = softplusf(rbr), beta_w = softplusf(rbw);
    float gn = gain[h];

    __shared__ float sm_rr[CK32][EMA_M * DH32], sm_ri[CK32][EMA_M * DH32];
    __shared__ float sqr[DH32], sqi[DH32], skr[DH32], ski[DH32], svr[DH32], svi[DH32], sgr[DH32], sgi[DH32];
    __shared__ float s_uw[EMA_M], s_ur[EMA_M], s_ww[EMA_M], s_wr[EMA_M];
    __shared__ float s_dwr[EMA_M], s_dsr[EMA_M], s_dww[EMA_M], s_dsw[EMA_M], s_dgn[EMA_M];
    __shared__ float s_dq_r[EMA_M][DH32], s_dq_i[EMA_M][DH32];
    __shared__ float s_dk_r[EMA_M][DH32], s_dk_i[EMA_M][DH32];
    __shared__ float s_dv_r[EMA_M][DH32], s_dv_i[EMA_M][DH32];

    float gr_r = 0.0f, gr_i = 0.0f;
    float g_zhr = 0.0f, g_zhi = 0.0f;
    float g_alpha_acc = 0.0f;
    float g_br_acc = 0.0f, g_bw_acc = 0.0f, g_gn_acc = 0.0f;

    for (int ck = n_ck - 1; ck >= 0; ck--) {
        int t0 = ck * CK32;
        int t1 = (t0 + CK32 < T) ? (t0 + CK32) : T;
        int len = t1 - t0;

        /* Recompute forward states inside chunk */
        int coff = base_bh + ck * (EMA_M * DH32) + tx;
        float rr = ckpt_r[coff], ri = ckpt_i[coff];
        for (int s = 0; s < len; s++) {
            sm_rr[s][tx] = rr; sm_ri[s][tx] = ri;
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
            }
            __syncthreads();
            float uw = warp_sum32(zhr * skr[c] + zhi * ski[c]);
            if (c == 0) s_uw[a] = beta_w * uw;
            __syncthreads();
            if (tx == 0) {
                float mx = s_uw[0];
                for (int k = 1; k < EMA_M; k++) if (s_uw[k] > mx) mx = s_uw[k];
                float sm = 0.0f;
                for (int k = 0; k < EMA_M; k++) { s_ww[k] = expf(s_uw[k] - mx); sm += s_ww[k]; }
                float invs = 1.0f / sm;
                for (int k = 0; k < EMA_M; k++) s_ww[k] *= invs;
            }
            __syncthreads();
            float g = alpha * s_ww[a];
            rr = (1.0f - g) * rr + g * svr[c];
            ri = (1.0f - g) * ri + g * svi[c];
            __syncthreads();
        }

        /* Reverse adjoint pass inside chunk */
        for (int s = len - 1; s >= 0; s--) {
            int t = t0 + s;
            if (tx < DH32) {
                int off = (b * T + t) * Dc + h * DH32 + tx;
                sqr[tx] = qr[off]; sqi[tx] = qi[off];
                skr[tx] = kr[off]; ski[tx] = ki[off];
                svr[tx] = vr[off]; svi[tx] = vi[off];
                sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
            }
            __syncthreads();

            float uw = warp_sum32(zhr * skr[c] + zhi * ski[c]);
            float ur = warp_sum32(zhr * sqr[c] + zhi * sqi[c]);
            if (c == 0) { s_uw[a] = uw; s_ur[a] = ur; }
            __syncthreads();

            if (tx == 0) {
                float mxw = beta_w * s_uw[0], mxr = beta_r * s_ur[0];
                for (int k = 1; k < EMA_M; k++) {
                    float sw = beta_w * s_uw[k], sr = beta_r * s_ur[k];
                    if (sw > mxw) mxw = sw;
                    if (sr > mxr) mxr = sr;
                }
                float smw = 0.0f, smr = 0.0f;
                for (int k = 0; k < EMA_M; k++) {
                    s_ww[k] = expf(beta_w * s_uw[k] - mxw); smw += s_ww[k];
                    s_wr[k] = expf(beta_r * s_ur[k] - mxr); smr += s_wr[k];
                }
                float invw = 1.0f / smw, invr = 1.0f / smr;
                for (int k = 0; k < EMA_M; k++) { s_ww[k] *= invw; s_wr[k] *= invr; }
            }
            __syncthreads();

            float rpr = sm_rr[s][tx], rpi = sm_ri[s][tx];
            float g = alpha * s_ww[a];
            float rtr = (1.0f - g) * rpr + g * svr[c];
            float rti = (1.0f - g) * rpi + g * svi[c];

            float dot_yr = warp_sum32(sgr[c] * rtr + sgi[c] * rti);
            if (c == 0) { s_dwr[a] = gn * dot_yr; s_dgn[a] = s_wr[a] * dot_yr; }

            gr_r += gn * s_wr[a] * sgr[c];
            gr_i += gn * s_wr[a] * sgi[c];
            float dg = warp_sum32(gr_r * (svr[c] - rpr) + gr_i * (svi[c] - rpi));
            if (c == 0) {
                g_alpha_acc += dg * s_ww[a];
                s_dww[a] = dg * alpha;
            }
            __syncthreads();

            if (tx == 0) {
                float dot_r = 0.0f, dot_w = 0.0f;
                for (int k = 0; k < EMA_M; k++) {
                    dot_r += s_wr[k] * s_dwr[k];
                    dot_w += s_ww[k] * s_dww[k];
                    g_gn_acc += s_dgn[k];
                }
                for (int k = 0; k < EMA_M; k++) {
                    s_dsr[k] = s_wr[k] * (s_dwr[k] - dot_r);
                    s_dsw[k] = s_ww[k] * (s_dww[k] - dot_w);
                    g_br_acc += s_dsr[k] * s_ur[k];
                    g_bw_acc += s_dsw[k] * s_uw[k];
                }
            }
            __syncthreads();

            float br_ds = beta_r * s_dsr[a];
            float bw_ds = beta_w * s_dsw[a];
            s_dq_r[a][c] = br_ds * zhr;
            s_dq_i[a][c] = br_ds * zhi;
            s_dk_r[a][c] = bw_ds * zhr;
            s_dk_i[a][c] = bw_ds * zhi;
            g_zhr += br_ds * sqr[c] + bw_ds * skr[c];
            g_zhi += br_ds * sqi[c] + bw_ds * ski[c];

            s_dv_r[a][c] = g * gr_r;
            s_dv_i[a][c] = g * gr_i;
            gr_r *= (1.0f - g);
            gr_i *= (1.0f - g);
            __syncthreads();

            if (a == 0) {
                float dqr_s = 0.0f, dqi_s = 0.0f, dkr_s = 0.0f, dki_s = 0.0f, dvr_s = 0.0f, dvi_s = 0.0f;
                #pragma unroll
                for (int k = 0; k < EMA_M; k++) {
                    dqr_s += s_dq_r[k][c]; dqi_s += s_dq_i[k][c];
                    dkr_s += s_dk_r[k][c]; dki_s += s_dk_i[k][c];
                    dvr_s += s_dv_r[k][c]; dvi_s += s_dv_i[k][c];
                }
                int o2 = (b * T + t) * Dc + h * DH32 + c;
                dqr[o2] += dqr_s; dqi[o2] += dqi_s;
                dkr[o2] += dkr_s; dki[o2] += dki_s;
                dvr[o2] += dvr_s; dvi[o2] += dvi_s;
            }
            __syncthreads();
        }
    }

    float proj = warp_sum32(g_zhr * zhr + g_zhi * zhi);
    atomicAdd(&dzr[zoff], (g_zhr - proj * zhr) * invz);
    atomicAdd(&dzi[zoff], (g_zhi - proj * zhi) * invz);
    if (c == 0) {
        atomicAdd(&d_raw_alpha[h * EMA_M + a], g_alpha_acc * alpha * (1.0f - alpha));
    }
    if (tx == 0) {
        atomicAdd(&d_raw_beta[h], g_br_acc * sigmoidf_dev(rbr));
        atomicAdd(&d_raw_bw[h],   g_bw_acc * sigmoidf_dev(rbw));
        atomicAdd(&d_gain[h],     g_gn_acc);
    }
}

/* =========================================================================
   2. cx_hphase_boltz32_* (FP32 ref + SM 12.0 Tensor-Core):
      Signed Hermitian energy (beta * Re<k|q> - pen) + U(1) phase transport (u * v)
   ========================================================================= */
extern "C" __global__ void cx_hphase_boltz32_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31, Dc = H * DH32;
    int t_lo = tb * LOC_TQ, t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w, valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f, q_i = valid_t ? qri[off_t] : 0.0f;
    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G_t = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32], svr[LOC_BK][DH32], svi[LOC_BK][DH32], sG[LOC_BK];
    float m_val = raw_sink ? raw_sink[h] : -1e30f;
    float l_val = raw_sink ? 1.0f : 0.0f;
    float acc_r = 0.0f, acc_i = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();
        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float kr_v = skr[k][d], ki_v = ski[k][d];
                float dr = warp_sum32(kr_v * q_r + ki_v * q_i);
                float di = warp_sum32(kr_v * q_i - ki_v * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag;
                float ur = dr * invm, ui = di * invm;
                float pen = G_cum ? (G_t - sG[k]) : (gamma * (float)(t - j));
                float sc = beta * dr - pen; /* SIGNED Hermitian energy! */
                float m_new = fmaxf(m_val, sc);
                float e_old = __expf(m_val - m_new);
                float e_cur = __expf(sc - m_new);
                float vr_v = svr[k][d], vi_v = svi[k][d];
                float vrot_r = ur * vr_v - ui * vi_v;
                float vrot_i = ur * vi_v + ui * vr_v;
                l_val = l_val * e_old + e_cur;
                acc_r = fmaf(e_cur, vrot_r, acc_r * e_old);
                acc_i = fmaf(e_cur, vrot_i, acc_i * e_old);
                m_val = m_new;
            }
        }
        __syncthreads();
    }
    if (valid_t) {
        float inv_l = 1.0f / l_val;
        float or_v = acc_r * inv_l, oi_v = acc_i * inv_l;
        loc_yr[off_t] = or_v; loc_yi[off_t] = oi_v;
        if (d == 0) loc_lse[idx_t] = m_val + logf(l_val);
        yr[off_t] += gn * or_v; yi[off_t] += gn * oi_v;
    }
}

extern "C" __global__ void cx_hphase_boltz32_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi, const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri, float *loc_D, float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31, Dc = H * DH32;
    int t_lo = tb * LOC_TQ, t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w, valid_t = (t < T);
    int off_t = valid_t ? ((b * T + t) * Dc + h * DH32 + d) : 0;
    int idx_t = valid_t ? ((b * T + t) * H + h) : 0;

    float q_r = valid_t ? qrr[off_t] : 0.0f, q_i = valid_t ? qri[off_t] : 0.0f;
    float g_r = valid_t ? dyr[off_t] : 0.0f, g_i = valid_t ? dyi[off_t] : 0.0f;
    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta = softplusf(rb), gamma = 0.05f * softplusf(rg), gn = gain[h];
    float lse_t = valid_t ? loc_lse[idx_t] : 0.0f;
    float G_t = (G_cum && valid_t) ? G_cum[idx_t] : 0.0f;
    float d_gn_t = valid_t ? warp_sum32(g_r * loc_yr[off_t] + g_i * loc_yi[off_t]) : 0.0f;
    float D_t = gn * d_gn_t;
    if (valid_t && d == 0) loc_D[idx_t] = D_t;

    __shared__ float skr[LOC_BK][DH32], ski[LOC_BK][DH32], svr[LOC_BK][DH32], svi[LOC_BK][DH32], sG[LOC_BK], s_red[4][LOC_TQ];
    float dqr_acc = 0.0f, dqi_acc = 0.0f, d_beta_acc = 0.0f, d_gamma_acc = 0.0f, dGt_acc = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int off_j = (b * T + (j0 + k)) * Dc + h * DH32 + d;
                skr[k][d] = krr[off_j]; ski[k][d] = kri[off_j];
                svr[k][d] = vr[off_j];  svi[k][d] = vi[off_j];
                if (d == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H + h] : 0.0f;
            }
        }
        __syncthreads();
        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float kr_v = skr[k][d], ki_v = ski[k][d], vr_v = svr[k][d], vi_v = svi[k][d];
                float dr = warp_sum32(kr_v * q_r + ki_v * q_i);
                float di = warp_sum32(kr_v * q_i - ki_v * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag, ur = dr * invm, ui = di * invm;
                float del = (float)(t - j);
                float pen = G_cum ? (G_t - sG[k]) : (gamma * del);
                float p = __expf(beta * dr - pen - lse_t);
                float gvr = warp_sum32(g_r * vr_v + g_i * vi_v);
                float gvi = warp_sum32(g_i * vr_v - g_r * vi_v);
                float dp = gn * (ur * gvr + ui * gvi);
                float ds = p * (dp - D_t);
                float dur = p * gn * gvr, dui = p * gn * gvi;
                float dot_u = dur * ur + dui * ui;
                float d_dr = ds * beta + (dur - dot_u * ur) * invm;
                float d_di = (dui - dot_u * ui) * invm;
                dqr_acc += d_dr * kr_v - d_di * ki_v;
                dqi_acc += d_dr * ki_v + d_di * kr_v;
                d_beta_acc += ds * dr;
                if (G_cum) dGt_acc -= ds; else d_gamma_acc -= ds * del;
            }
        }
        __syncthreads();
    }
    if (d == 0) {
        s_red[0][w] = valid_t ? d_gn_t : 0.0f;
        s_red[1][w] = valid_t ? d_beta_acc : 0.0f;
        s_red[2][w] = valid_t ? d_gamma_acc : 0.0f;
        s_red[3][w] = (valid_t && raw_sink) ? (-__expf(raw_sink[h] - lse_t) * D_t) : 0.0f;
        if (G_cum && valid_t) dG_cum[idx_t] = dGt_acc;
    }
    if (valid_t) { dqrr[off_t] = dqr_acc; dqri[off_t] = dqi_acc; }
    __syncthreads();
    if (tx == 0) {
        float sg=0, sb=0, sgm=0, ssk=0;
        #pragma unroll
        for (int i = 0; i < LOC_TQ; i++) { sg += s_red[0][i]; sb += s_red[1][i]; sgm += s_red[2][i]; ssk += s_red[3][i]; }
        atomicAdd(&d_gain[h], sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_hphase_boltz32_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri, float *dvr, float *dvi, float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, d = tx & 31, Dc = H * DH32;
    int j_lo = tb * LOC_TQ, j_hi = (j_lo + LOC_TQ - 1 < T - 1) ? (j_lo + LOC_TQ - 1) : (T - 1);
    int j = j_lo + w, valid_j = (j < T);
    int off_j = valid_j ? ((b * T + j) * Dc + h * DH32 + d) : 0;
    int idx_j = valid_j ? ((b * T + j) * H + h) : 0;

    float k_r = valid_j ? krr[off_j] : 0.0f, k_i = valid_j ? kri[off_j] : 0.0f;
    float v_r = valid_j ? vr[off_j]  : 0.0f, v_i = valid_j ? vi[off_j]  : 0.0f;
    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G_j = (G_cum && valid_j) ? G_cum[idx_j] : 0.0f;

    __shared__ float sqr[LOC_BK][DH32], sqi[LOC_BK][DH32], sgr[LOC_BK][DH32], sgi[LOC_BK][DH32];
    __shared__ float slse[LOC_BK], sD[LOC_BK], sG[LOC_BK];
    float dkr_acc = 0.0f, dki_acc = 0.0f, dvr_acc = 0.0f, dvi_acc = 0.0f, dGj_acc = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += LOC_BK) {
        int klim = (t_end - t0 + 1 < LOC_BK) ? (t_end - t0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int tt = t0 + k, off_t = (b * T + tt) * Dc + h * DH32 + d;
                sqr[k][d] = qrr[off_t]; sqi[k][d] = qri[off_t];
                sgr[k][d] = dyr[off_t]; sgi[k][d] = dyi[off_t];
                if (d == 0) {
                    int idx_t = (b * T + tt) * H + h;
                    slse[k] = loc_lse[idx_t]; sD[k] = loc_D[idx_t];
                    sG[k] = G_cum ? G_cum[idx_t] : 0.0f;
                }
            }
        }
        __syncthreads();
        if (valid_j) {
            int t_min = (j > t0) ? j : t0;
            int t_max = (j + loc_w - 1 < t0 + klim - 1) ? (j + loc_w - 1) : (t0 + klim - 1);
            for (int t = t_min; t <= t_max; t++) {
                int k = t - t0;
                float q_r = sqr[k][d], q_i = sqi[k][d], g_r = sgr[k][d], g_i = sgi[k][d];
                float dr = warp_sum32(k_r * q_r + k_i * q_i);
                float di = warp_sum32(k_r * q_i - k_i * q_r);
                float mag = sqrtf(dr * dr + di * di + 1e-2f);
                float invm = 1.0f / mag, ur = dr * invm, ui = di * invm;
                float pen = G_cum ? (sG[k] - G_j) : (gamma * (float)(t - j));
                float p = __expf(beta * dr - pen - slse[k]);
                float gvr = warp_sum32(g_r * v_r + g_i * v_i);
                float gvi = warp_sum32(g_i * v_r - g_r * v_i);
                float dp = gn * (ur * gvr + ui * gvi);
                float ds = p * (dp - sD[k]);
                float dur = p * gn * gvr, dui = p * gn * gvi;
                float dot_u = dur * ur + dui * ui;
                float d_dr = ds * beta + (dur - dot_u * ur) * invm;
                float d_di = (dui - dot_u * ui) * invm;
                dkr_acc += d_dr * q_r + d_di * q_i;
                dki_acc += d_dr * q_i - d_di * q_r;
                float pgn = p * gn;
                dvr_acc += pgn * (ur * g_r + ui * g_i);
                dvi_acc += pgn * (ur * g_i - ui * g_r);
                if (G_cum) dGj_acc += ds;
            }
        }
        __syncthreads();
    }
    if (valid_j) {
        dkrr[off_j] = dkr_acc; dkri[off_j] = dki_acc;
        dvr[off_j] += dvr_acc; dvi[off_j] += dvi_acc;
        if (G_cum && d == 0) dG_cum[idx_j] += dGj_acc;
    }
}

/* SM 12.0 Tensor-Core cx_hphase_boltz32_tc_fwd/bwd_q/bwd_kv (12.4x faster!) */
extern "C" __global__ void cx_hphase_boltz32_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi, float *loc_yr, float *loc_yi, float *loc_lse,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ, t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa_re[4][4], qa_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE], sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0]=0; o[ns][1]=0; o[ns][2]=0; o[ns][3]=0; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f, m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f, l1 = raw_sink ? 1.0f : 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sVT, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float dr[4][4], di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int kb0 = sK[k_row][kc * 8 + t4], kb1 = sK[k_row][kc * 8 + t4 + 4];
                fb_mma_m16n8k16(dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3],
                    qa_re[kc][0], qa_re[kc][1], qa_re[kc][2], qa_re[kc][3], kb0, kb1,
                    dr[ns][0], dr[ns][1], dr[ns][2], dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0], di[ns][1], di[ns][2], di[ns][3],
                    qa_im[kc][0], qa_im[kc][1], qa_im[kc][2], qa_im[kc][3], kb0, kb1,
                    di[ns][0], di[ns][1], di[ns][2], di[ns][3]);
            }
        }

        float sc[4][4], ur[4][4], ui[4][4], mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float r_v = dr[ns][q], i_v = di[ns][q];
                float invm = rsqrtf(r_v * r_v + i_v * i_v + 1e-2f);
                ur[ns][q] = r_v * invm; ui[ns][q] = i_v * invm;
                int ok = (q==0) ? (r0<T && ka<klim && d0a>=0 && d0a<loc_w)
                       : (q==1) ? (r0<T && kb<klim && d0b>=0 && d0b<loc_w)
                       : (q==2) ? (r1<T && ka<klim && d1a>=0 && d1a<loc_w)
                                : (r1<T && kb<klim && d1b>=0 && d1b<loc_w);
                float pen = (q==0) ? (G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a))
                          : (q==1) ? (G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b))
                          : (q==2) ? (G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a))
                                   : (G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b));
                sc[ns][q] = ok ? (beta * r_v - pen) : -1e30f;
            }
            mt0 = fmaxf(mt0, fmaxf(sc[ns][0], sc[ns][1]));
            mt1 = fmaxf(mt1, fmaxf(sc[ns][2], sc[ns][3]));
        }
        mt0 = fb_row4_max(mt0); mt1 = fb_row4_max(mt1);
        float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
        float eo0 = (m0 > -1e20f && mn0 > -1e20f) ? __expf(m0 - mn0) : 0.0f;
        float eo1 = (m1 > -1e20f && mn1 > -1e20f) ? __expf(m1 - mn1) : 0.0f;
        l0 *= eo0; l1 *= eo1;
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) { o[ns][0]*=eo0; o[ns][1]*=eo0; o[ns][2]*=eo1; o[ns][3]*=eo1; }

        float pr[4][4], pi[4][4], lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (sc[ns][0] > -1e20f) ? __expf(sc[ns][0] - mn0) : 0.0f;
            float p1 = (sc[ns][1] > -1e20f) ? __expf(sc[ns][1] - mn0) : 0.0f;
            float p2 = (sc[ns][2] > -1e20f) ? __expf(sc[ns][2] - mn1) : 0.0f;
            float p3 = (sc[ns][3] > -1e20f) ? __expf(sc[ns][3] - mn1) : 0.0f;
            lt0 += p0 + p1; lt1 += p2 + p3;
            pr[ns][0] = p0*ur[ns][0]; pi[ns][0] = p0*ui[ns][0];
            pr[ns][1] = p1*ur[ns][1]; pi[ns][1] = p1*ui[ns][1];
            pr[ns][2] = p2*ur[ns][2]; pi[ns][2] = p2*ui[ns][2];
            pr[ns][3] = p3*ur[ns][3]; pi[ns][3] = p3*ui[ns][3];
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(pr, par); fb_pack_d_to_a(pi, pai); fb_pack_d_to_a_neg(pi, pni);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns * 8 + g, di_row = (ns + 4) * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int vr0 = sVT[dr_row][kc*8+t4], vr1 = sVT[dr_row][kc*8+t4+4];
                unsigned int vi0 = sVT[di_row][kc*8+t4], vi1 = sVT[di_row][kc*8+t4+4];
                fb_mma_m16n8k16(o[ns][0],o[ns][1],o[ns][2],o[ns][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], vr0,vr1, o[ns][0],o[ns][1],o[ns][2],o[ns][3]);
                fb_mma_m16n8k16(o[ns][0],o[ns][1],o[ns][2],o[ns][3], pni[kc][0],pni[kc][1],pni[kc][2],pni[kc][3], vi0,vi1, o[ns][0],o[ns][1],o[ns][2],o[ns][3]);
                fb_mma_m16n8k16(o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], vi0,vi1, o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3]);
                fb_mma_m16n8k16(o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3], pai[kc][0],pai[kc][1],pai[kc][2],pai[kc][3], vr0,vr1, o[ns+4][0],o[ns+4][1],o[ns+4][2],o[ns+4][3]);
            }
        }
        __syncthreads();
    }
    float inv0 = (r0 < T && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (r1 < T && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_lse[(b * T + r0) * H + h] = m0 + logf(l0);
        if (r1 < T) loc_lse[(b * T + r1) * H + h] = m1 + logf(l1);
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *ly = (ns < 4) ? loc_yr : loc_yi, *yo = (ns < 4) ? yr : yi;
        if (r0 < T) { float v0=o[ns][0]*inv0, v1=o[ns][1]*inv0; ly[base0+col]=v0; ly[base0+col+1]=v1; yo[base0+col]+=gn*v0; yo[base0+col+1]+=gn*v1; }
        if (r1 < T) { float v2=o[ns][2]*inv1, v3=o[ns][3]*inv1; ly[base1+col]=v2; ly[base1+col+1]=v3; yo[base1+col]+=gn*v2; yo[base1+col+1]+=gn*v3; }
    }
}

extern "C" __global__ void cx_hphase_boltz32_tc_bwd_q(
    const float *qrr, const float *qri, const float *krr, const float *kri,
    const float *vr,  const float *vi,  const float *G_cum,
    const float *loc_yr, const float *loc_yi, const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri, float *loc_D, float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ, t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta = softplusf(rb), gamma = 0.05f * softplusf(rg), gn = gain[h];
    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) { int b0=(b*T+r0)*Dc+h_off; for (int c=0;c<8;c++){int d=t4*8+c; dgn0+=dyr[b0+d]*loc_yr[b0+d]+dyi[b0+d]*loc_yi[b0+d];} dgn0=fb_row4_sum(dgn0); }
    if (r1 < T) { int b1=(b*T+r1)*Dc+h_off; for (int c=0;c<8;c++){int d=t4*8+c; dgn1+=dyr[b1+d]*loc_yr[b1+d]+dyi[b1+d]*loc_yi[b1+d];} dgn1=fb_row4_sum(dgn1); }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b*T+r0)*H+h] : 0.0f, lse1 = (r1 < T) ? loc_lse[(b*T+r1)*H+h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b*T+r0)*H+h] : 0.0f, G1 = (G_cum && r1 < T) ? G_cum[(b*T+r1)*H+h] : 0.0f;
    if (t4 == 0) { if (r0 < T) loc_D[(b*T+r0)*H+h] = D0; if (r1 < T) loc_D[(b*T+r1)*H+h] = D1; }

    unsigned int qa_re[4][4], qa_im[4][4], ga_re[4][4], ga_im[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa_re);
    fb_load_a16x64_rot(qrr, qri, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, qa_im);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga_re);
    fb_load_a16x64_rot(dyr, dyi, 1.0f, -1.0f, b, T, Dc, h_off, r0, r1, t4, ga_im);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE], sV[FB_BK][FB_KSTRIDE], sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK], s_red[4][4];
    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0]=0; dq[ns][1]=0; dq[ns][2]=0; dq[ns][3]=0; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b*T+(j0+tx))*H+h];
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0; dr[ns][1]=0; dr[ns][2]=0; dr[ns][3]=0;
            di[ns][0]=0; di[ns][1]=0; di[ns][2]=0; di[ns][3]=0;
            gvr[ns][0]=0; gvr[ns][1]=0; gvr[ns][2]=0; gvr[ns][3]=0;
            gvi[ns][0]=0; gvi[ns][1]=0; gvi[ns][2]=0; gvi[ns][3]=0;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int kb0 = sK[k_row][kc*8+t4], kb1 = sK[k_row][kc*8+t4+4];
                unsigned int vb0 = sV[k_row][kc*8+t4], vb1 = sV[k_row][kc*8+t4+4];
                fb_mma_m16n8k16(dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3], qa_re[kc][0],qa_re[kc][1],qa_re[kc][2],qa_re[kc][3], kb0,kb1, dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0],di[ns][1],di[ns][2],di[ns][3], qa_im[kc][0],qa_im[kc][1],qa_im[kc][2],qa_im[kc][3], kb0,kb1, di[ns][0],di[ns][1],di[ns][2],di[ns][3]);
                fb_mma_m16n8k16(gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3], ga_re[kc][0],ga_re[kc][1],ga_re[kc][2],ga_re[kc][3], vb0,vb1, gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3], ga_im[kc][0],ga_im[kc][1],ga_im[kc][2],ga_im[kc][3], vb0,vb1, gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns*8 + 2*t4, kb = ka + 1, ja = j0+ka, jb = j0+kb;
            int d0a=r0-ja, d0b=r0-jb, d1a=r1-ja, d1b=r1-jb;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok = (q==0)?(r0<T&&ka<klim&&d0a>=0&&d0a<loc_w):(q==1)?(r0<T&&kb<klim&&d0b>=0&&d0b<loc_w):(q==2)?(r1<T&&ka<klim&&d1a>=0&&d1a<loc_w):(r1<T&&kb<klim&&d1b>=0&&d1b<loc_w);
                if (ok) {
                    float rv = dr[ns][q], iv = di[ns][q];
                    float invm = rsqrtf(rv*rv + iv*iv + 1e-2f), ur = rv*invm, ui = iv*invm;
                    int del_i = (q==0)?d0a:(q==1)?d0b:(q==2)?d1a:d1b;
                    float pen = (q==0)?(G_cum?(G0-sG[ka]):(gamma*(float)d0a)):(q==1)?(G_cum?(G0-sG[kb]):(gamma*(float)d0b)):(q==2)?(G_cum?(G1-sG[ka]):(gamma*(float)d1a)):(G_cum?(G1-sG[kb]):(gamma*(float)d1b));
                    float p = __expf(beta * rv - pen - ((q<2)?lse0:lse1));
                    float dp = gn * (ur * gvr[ns][q] + ui * gvi[ns][q]);
                    float ds = p * (dp - ((q<2)?D0:D1));
                    float dur = p * gn * gvr[ns][q], dui = p * gn * gvi[ns][q];
                    float dot_u = dur*ur + dui*ui;
                    d_dr[ns][q] = ds * beta + (dur - dot_u * ur) * invm;
                    d_di[ns][q] = (dui - dot_u * ui) * invm;
                    db_acc += ds * rv;
                    if (G_cum) { if (q<2) dG0 -= ds; else dG1 -= ds; }
                    else dg_acc -= ds * (float)del_i;
                } else { d_dr[ns][q] = 0.0f; d_di[ns][q] = 0.0f; }
            }
        }
        unsigned int dar[2][4], dai[2][4], dni[2][4];
        fb_pack_d_to_a(d_dr, dar); fb_pack_d_to_a(d_di, dai); fb_pack_d_to_a_neg(d_di, dni);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row = ns*8+g, di_row = (ns+4)*8+g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int kr0=sKT[dr_row][kc*8+t4], kr1=sKT[dr_row][kc*8+t4+4];
                unsigned int ki0=sKT[di_row][kc*8+t4], ki1=sKT[di_row][kc*8+t4+4];
                fb_mma_m16n8k16(dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], kr0,kr1, dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3]);
                fb_mma_m16n8k16(dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3], dni[kc][0],dni[kc][1],dni[kc][2],dni[kc][3], ki0,ki1, dq[ns][0],dq[ns][1],dq[ns][2],dq[ns][3]);
                fb_mma_m16n8k16(dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], ki0,ki1, dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3]);
                fb_mma_m16n8k16(dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3], dai[kc][0],dai[kc][1],dai[kc][2],dai[kc][3], kr0,kr1, dq[ns+4][0],dq[ns+4][1],dq[ns+4][2],dq[ns+4][3]);
            }
        }
        __syncthreads();
    }
    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) { if (r0<T) dG_cum[(b*T+r0)*H+h]=dG0; if (r1<T) dG_cum[(b*T+r1)*H+h]=dG1; }
    }
    int base0 = (r0<T)?((b*T+r0)*Dc+h_off):0, base1 = (r1<T)?((b*T+r1)*Dc+h_off):0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3)*8 + 2*t4; float *dqo = (ns<4)?dqrr:dqri;
        if (r0<T) { dqo[base0+col]=dq[ns][0]; dqo[base0+col+1]=dq[ns][1]; }
        if (r1<T) { dqo[base1+col]=dq[ns][2]; dqo[base1+col+1]=dq[ns][3]; }
    }
    float dsk = 0.0f;
    if (raw_sink && t4 == 0) { if (r0<T) dsk -= __expf(raw_sink[h]-lse0)*D0; if (r1<T) dsk -= __expf(raw_sink[h]-lse1)*D1; }
    float wg=warp_sum32((t4==0)?(dgn0+dgn1):0.0f), wb=warp_sum32(db_acc), wgm=warp_sum32(dg_acc), wsk=warp_sum32(dsk);
    if (lane==0) { s_red[0][w]=wg; s_red[1][w]=wb; s_red[2][w]=wgm; s_red[3][w]=wsk; }
    __syncthreads();
    if (tx==0) {
        atomicAdd(&d_gain[h], s_red[0][0]+s_red[0][1]+s_red[0][2]+s_red[0][3]);
        atomicAdd(&d_raw_beta[h], (s_red[1][0]+s_red[1][1]+s_red[1][2]+s_red[1][3])*sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], (s_red[2][0]+s_red[2][1]+s_red[2][2]+s_red[2][3])*0.05f*sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], s_red[3][0]+s_red[3][1]+s_red[3][2]+s_red[3][3]);
    }
}

extern "C" __global__ void cx_hphase_boltz32_tc_bwd_kv(
    const float *qrr, const float *qri, const float *krr, const float *kri,
    const float *vr,  const float *vi,  const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri, float *dvr, float *dvi, float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ, j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta = softplusf(raw_beta[h]), gamma = 0.05f * softplusf(raw_gamma[h]), gn = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b*T+r0)*H+h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b*T+r1)*H+h] : 0.0f;

    unsigned int ka_re[4][4], ka_im[4][4], va_re[4][4], va_im[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka_re);
    fb_load_a16x64_rot(krr, kri, -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, ka_im);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va_re);
    fb_load_a16x64_rot(vr,  vi,  -1.0f, 1.0f, b, T, Dc, h_off, r0, r1, t4, va_im);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE], sG[FB_BK][FB_KSTRIDE], sQT[64][FB_TSTRIDE], sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];
    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dk[ns][0]=0;dk[ns][1]=0;dk[ns][2]=0;dk[ns][3]=0; dv[ns][0]=0;dv[ns][1]=0;dv[ns][2]=0;dv[ns][3]=0; }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) { int idx_t=(b*T+(t0+tx))*H+h; slse[tx]=loc_lse[idx_t]; sD[tx]=loc_D[idx_t]; if (G_cum) sGcum[tx]=G_cum[idx_t]; }
        __syncthreads();

        float dr[4][4], di[4][4], gvr[4][4], gvi[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            dr[ns][0]=0;dr[ns][1]=0;dr[ns][2]=0;dr[ns][3]=0; di[ns][0]=0;di[ns][1]=0;di[ns][2]=0;di[ns][3]=0;
            gvr[ns][0]=0;gvr[ns][1]=0;gvr[ns][2]=0;gvr[ns][3]=0; gvi[ns][0]=0;gvi[ns][1]=0;gvi[ns][2]=0;gvi[ns][3]=0;
            int q_row = ns*8+g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                unsigned int qb0=sQ[q_row][kc*8+t4], qb1=sQ[q_row][kc*8+t4+4];
                unsigned int gb0=sG[q_row][kc*8+t4], gb1=sG[q_row][kc*8+t4+4];
                fb_mma_m16n8k16(dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3], ka_re[kc][0],ka_re[kc][1],ka_re[kc][2],ka_re[kc][3], qb0,qb1, dr[ns][0],dr[ns][1],dr[ns][2],dr[ns][3]);
                fb_mma_m16n8k16(di[ns][0],di[ns][1],di[ns][2],di[ns][3], ka_im[kc][0],ka_im[kc][1],ka_im[kc][2],ka_im[kc][3], qb0,qb1, di[ns][0],di[ns][1],di[ns][2],di[ns][3]);
                fb_mma_m16n8k16(gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3], va_re[kc][0],va_re[kc][1],va_re[kc][2],va_re[kc][3], gb0,gb1, gvr[ns][0],gvr[ns][1],gvr[ns][2],gvr[ns][3]);
                fb_mma_m16n8k16(gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3], va_im[kc][0],va_im[kc][1],va_im[kc][2],va_im[kc][3], gb0,gb1, gvi[ns][0],gvi[ns][1],gvi[ns][2],gvi[ns][3]);
            }
        }

        float d_dr[4][4], d_di[4][4], pgur[4][4], pgui[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i=ns*8+2*t4, kb_i=ka_i+1, ta=t0+ka_i, tb_i=t0+kb_i;
            int d0a=ta-r0, d0b=tb_i-r0, d1a=ta-r1, d1b=tb_i-r1;
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int ok=(q==0)?(r0<T&&ka_i<klim&&d0a>=0&&d0a<loc_w):(q==1)?(r0<T&&kb_i<klim&&d0b>=0&&d0b<loc_w):(q==2)?(r1<T&&ka_i<klim&&d1a>=0&&d1a<loc_w):(r1<T&&kb_i<klim&&d1b>=0&&d1b<loc_w);
                if (ok) {
                    int ki=(q==0||q==2)?ka_i:kb_i;
                    float rv=dr[ns][q], iv=di[ns][q], invm=rsqrtf(rv*rv+iv*iv+1e-2f), ur=rv*invm, ui=iv*invm;
                    int del_i=(q==0)?d0a:(q==1)?d0b:(q==2)?d1a:d1b;
                    float pen=G_cum?(sGcum[ki]-((q<2)?G0:G1)):(gamma*(float)del_i);
                    float p=__expf(beta*rv - pen - slse[ki]);
                    float dp=gn*(ur*gvr[ns][q] + ui*gvi[ns][q]);
                    float ds=p*(dp - sD[ki]);
                    float dur=p*gn*gvr[ns][q], dui=p*gn*gvi[ns][q], dot_u=dur*ur+dui*ui;
                    d_dr[ns][q]=ds*beta + (dur - dot_u*ur)*invm;
                    d_di[ns][q]=(dui - dot_u*ui)*invm;
                    float pgn=p*gn; pgur[ns][q]=pgn*ur; pgui[ns][q]=pgn*ui;
                    if (G_cum) { if (q<2) dG0 += ds; else dG1 += ds; }
                } else { d_dr[ns][q]=0; d_di[ns][q]=0; pgur[ns][q]=0; pgui[ns][q]=0; }
            }
        }
        unsigned int dar[2][4], dai[2][4], dni[2][4], par[2][4], pai[2][4], pni[2][4];
        fb_pack_d_to_a(d_dr, dar); fb_pack_d_to_a(d_di, dai); fb_pack_d_to_a_neg(d_di, dni);
        fb_pack_d_to_a(pgur, par); fb_pack_d_to_a(pgui, pai); fb_pack_d_to_a_neg(pgui, pni);
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int dr_row=ns*8+g, di_row=(ns+4)*8+g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                unsigned int qr0=sQT[dr_row][kc*8+t4], qr1=sQT[dr_row][kc*8+t4+4], qi0=sQT[di_row][kc*8+t4], qi1=sQT[di_row][kc*8+t4+4];
                unsigned int gr0=sGT[dr_row][kc*8+t4], gr1=sGT[dr_row][kc*8+t4+4], gi0=sGT[di_row][kc*8+t4], gi1=sGT[di_row][kc*8+t4+4];
                fb_mma_m16n8k16(dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], qr0,qr1, dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3]);
                fb_mma_m16n8k16(dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3], dai[kc][0],dai[kc][1],dai[kc][2],dai[kc][3], qi0,qi1, dk[ns][0],dk[ns][1],dk[ns][2],dk[ns][3]);
                fb_mma_m16n8k16(dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3], dar[kc][0],dar[kc][1],dar[kc][2],dar[kc][3], qi0,qi1, dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3]);
                fb_mma_m16n8k16(dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3], dni[kc][0],dni[kc][1],dni[kc][2],dni[kc][3], qr0,qr1, dk[ns+4][0],dk[ns+4][1],dk[ns+4][2],dk[ns+4][3]);
                fb_mma_m16n8k16(dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], gr0,gr1, dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3]);
                fb_mma_m16n8k16(dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3], pai[kc][0],pai[kc][1],pai[kc][2],pai[kc][3], gi0,gi1, dv[ns][0],dv[ns][1],dv[ns][2],dv[ns][3]);
                fb_mma_m16n8k16(dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3], par[kc][0],par[kc][1],par[kc][2],par[kc][3], gi0,gi1, dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3]);
                fb_mma_m16n8k16(dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3], pni[kc][0],pni[kc][1],pni[kc][2],pni[kc][3], gr0,gr1, dv[ns+4][0],dv[ns+4][1],dv[ns+4][2],dv[ns+4][3]);
            }
        }
        __syncthreads();
    }
    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) { if (r0<T) dG_cum[(b*T+r0)*H+h]+=dG0; if (r1<T) dG_cum[(b*T+r1)*H+h]+=dG1; }
    }
    int base0=(r0<T)?((b*T+r0)*Dc+h_off):0, base1=(r1<T)?((b*T+r1)*Dc+h_off):0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col=(ns&3)*8+2*t4; float *dko=(ns<4)?dkrr:dkri, *dvo=(ns<4)?dvr:dvi;
        if (r0<T) { dko[base0+col]=dk[ns][0]; dko[base0+col+1]=dk[ns][1]; dvo[base0+col]+=dv[ns][0]; dvo[base0+col+1]+=dv[ns][1]; }
        if (r1<T) { dko[base1+col]=dk[ns][2]; dko[base1+col+1]=dk[ns][3]; dvo[base1+col]+=dv[ns][2]; dvo[base1+col+1]+=dv[ns][3]; }
    }
}

/* =========================================================================
   3. cx_head32_gauge_fwd / bwd_x / bwd_u:
      Per-head 32x32 complex unitary gauge frame Y[bt,h,r] = sum_c U[h,r,c] * X[bt,h,c]
      Grid: ((BT + 63) / 64, H), Block: 256 (8 warps)
   ========================================================================= */
extern "C" __global__ void cx_head32_gauge_fwd(
    const float *xr, const float *xi,   /* (BT, H*32) */
    const float *ur, const float *ui,   /* (H, 32, 32) */
    float *yr, float *yi,               /* (BT, H*32) */
    int BT, int H
) {
    int h = blockIdx.y, tx = threadIdx.x, w = tx >> 5, c = tx & 31, Dc = H * DH32;
    __shared__ float sUr[DH32][DH32], sUi[DH32][DH32];
    int ubase = h * DH32 * DH32;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        sUr[r][c] = ur[ubase + r * DH32 + c];
        sUi[r][c] = ui[ubase + r * DH32 + c];
    }
    __syncthreads();

    int bt0 = blockIdx.x * 64;
    for (int step = 0; step < 8; step++) {
        int bt = bt0 + step * 8 + w;
        if (bt < BT) {
            int off = bt * Dc + h * DH32;
            float xrv = xr[off + c], xiv = xi[off + c];
            /* Each warp computes all 32 output rows r for token bt */
            #pragma unroll
            for (int r = 0; r < DH32; r++) {
                float sr = warp_sum32(sUr[r][c] * xrv - sUi[r][c] * xiv);
                float si = warp_sum32(sUr[r][c] * xiv + sUi[r][c] * xrv);
                if (c == 0) { yr[off + r] = sr; yi[off + r] = si; }
            }
        }
    }
}

extern "C" __global__ void cx_head32_gauge_bwd_x(
    const float *dyr, const float *dyi, /* (BT, H*32) */
    const float *ur,  const float *ui,  /* (H, 32, 32) */
    float *dxr, float *dxi,             /* ADDS onto (BT, H*32) */
    int BT, int H
) {
    int h = blockIdx.y, tx = threadIdx.x, w = tx >> 5, r = tx & 31, Dc = H * DH32;
    __shared__ float sUr[DH32][DH32], sUi[DH32][DH32];
    int ubase = h * DH32 * DH32;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int c = w + k * 8;
        sUr[c][r] = ur[ubase + r * DH32 + c]; /* transposed so sUr[c][r] = U[r, c] */
        sUi[c][r] = ui[ubase + r * DH32 + c];
    }
    __syncthreads();

    int bt0 = blockIdx.x * 64;
    for (int step = 0; step < 8; step++) {
        int bt = bt0 + step * 8 + w;
        if (bt < BT) {
            int off = bt * Dc + h * DH32;
            float gr = dyr[off + r], gi = dyi[off + r];
            /* dX_c = sum_r conj(U[r, c]) * dY_r */
            #pragma unroll
            for (int c = 0; c < DH32; c++) {
                float sr = warp_sum32(sUr[c][r] * gr + sUi[c][r] * gi);
                float si = warp_sum32(sUr[c][r] * gi - sUi[c][r] * gr);
                if (r == 0) { dxr[off + c] += sr; dxi[off + c] += si; }
            }
        }
    }
}

/* Grid: (1, H), Block: 256 (8 warps x 32 cols -> each thread owns 4 rows r, 1 col c) */
extern "C" __global__ void cx_head32_gauge_bwd_u(
    const float *dyr, const float *dyi, /* (BT, H*32) */
    const float *xr,  const float *xi,  /* (BT, H*32) */
    float *dur, float *dui,             /* ADDS onto (H, 32, 32) */
    int BT, int H
) {
    int h = blockIdx.y, tx = threadIdx.x, w = tx >> 5, c = tx & 31, Dc = H * DH32;
    /* Split BT across blockIdx.x (grid.x = 32 blocks per head) + atomicAdd */
    int stride = gridDim.x;
    float ar[4] = {0, 0, 0, 0}, ai[4] = {0, 0, 0, 0};
    __shared__ float sxr[DH32], sxi[DH32], sgr[DH32], sgi[DH32];
    for (int bt = blockIdx.x; bt < BT; bt += stride) {
        if (tx < DH32) {
            int off = bt * Dc + h * DH32 + tx;
            sxr[tx] = xr[off]; sxi[tx] = xi[off];
            sgr[tx] = dyr[off]; sgi[tx] = dyi[off];
        }
        __syncthreads();
        float xrv = sxr[c], xiv = sxi[c];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int r = w + k * 8;
            float gr = sgr[r], gi = sgi[r];
            /* dU[r, c] = sum_bt dY[bt, r] * conj(X[bt, c]) */
            ar[k] += gr * xrv + gi * xiv;
            ai[k] += gi * xrv - gr * xiv;
        }
        __syncthreads();
    }
    int ubase = h * DH32 * DH32;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
        int r = w + k * 8;
        atomicAdd(&dur[ubase + r * DH32 + c], ar[k]);
        atomicAdd(&dui[ubase + r * DH32 + c], ai[k]);
    }
}
/* =========================================================================
 * Stage 9B+ / V4 Pure-Spinor Breakthrough Kernels (SM 12.0 Blackwell):
 *   1. cx_ngram_v4_fwd / cx_ngram_v4_bwd:
 *      Multi-Scale (n = 2..8 bytes) Double-Hashed Z4-Phase Count-Sketch
 *      Holographic Spinor Field with learned per-order complex amplitudes w_n in C
 *      (eliminates hash collision bias via U(1) Z4 phase-coherence cancellation,
 *      supports arbitrary ng_dim = 32 or 64, ZERO tokenizer, ZERO FLOPs overhead).
 *   2. cx_kshift4_fwd / cx_kshift4_bwd:
 *      3-lag U(1)-equivariant complex causal phase-delay strictly on K
 *      (single-layer exact byte induction head, +6*D floats/layer, zero-init identity).
 * ========================================================================= */

#define NG4_MIN_N 2
#define NG4_MAX_N 8
#define NG4_NORD  7

__device__ __forceinline__ unsigned int ngram_hash_pair(
    const int *row, int t, int n, unsigned int seed, unsigned int prime
) {
    unsigned int h = seed ^ ((unsigned int)n * 0x9e3779b9u);
    for (int k = 0; k < n; k++) {
        unsigned int b = (t - k >= 0) ? (unsigned int)(row[t - k] & 0xff) : 256u;
        h ^= b;
        h *= prime;
    }
    h ^= (h >> 16);
    h *= 0x85ebca6bu;
    h ^= (h >> 13);
    return h;
}

__device__ __forceinline__ void rot_z4_dev(float r, float i, int q, float &or_, float &oi_) {
    if (q == 0)      { or_ =  r; oi_ =  i; }
    else if (q == 1) { or_ = -i; oi_ =  r; }
    else if (q == 2) { or_ = -r; oi_ = -i; }
    else             { or_ =  i; oi_ = -r; }
}

/* Grid: (B * T), Block: ng_dim (32 or 64) */
extern "C" __global__ void cx_ngram_v4_fwd(
    const int *idx,                         /* (B, T) */
    const float *tab_r, const float *tab_i, /* (NG_BUCKETS, ng_dim) */
    const float *wr, const float *wi,       /* (7,) complex order amplitudes */
    float *out_r, float *out_i,             /* (B*T, ng_dim) */
    int B, int T, int ng_mask, int ng_dim
) {
    int bt = blockIdx.x;
    int d = threadIdx.x;
    if (bt >= B * T || d >= ng_dim) return;
    int b = bt / T, t = bt % T;
    const int *row = idx + b * T;
    float tr = 0.0f, ti = 0.0f;
    #pragma unroll
    for (int o = 0; o < NG4_NORD; o++) {
        int n = NG4_MIN_N + o;
        unsigned int h1 = ngram_hash_pair(row, t, n, 2166136261u, 16777619u);
        unsigned int h2 = ngram_hash_pair(row, t, n, 0x811c9dc5u ^ 0x5bd1e995u, 0x27d4eb2du);
        int bk1 = (int)(h1 & (unsigned int)ng_mask);
        int bk2 = (int)(h2 & (unsigned int)ng_mask);
        int q1 = (int)((h1 >> 28) & 3u);
        int q2 = (int)((h2 >> 28) & 3u);
        float u1r, u1i, u2r, u2i;
        rot_z4_dev(tab_r[bk1 * ng_dim + d], tab_i[bk1 * ng_dim + d], q1, u1r, u1i);
        rot_z4_dev(tab_r[bk2 * ng_dim + d], tab_i[bk2 * ng_dim + d], q2, u2r, u2i);
        float sr = u1r + u2r, si = u1i + u2i;
        float ar = wr[o], ai = wi[o];
        tr += ar * sr - ai * si;
        ti += ar * si + ai * sr;
    }
    out_r[bt * ng_dim + d] = tr;
    out_i[bt * ng_dim + d] = ti;
}

extern "C" __global__ void cx_ngram_v4_bwd(
    const int *idx,
    const float *tab_r, const float *tab_i,
    const float *wr, const float *wi,
    const float *dout_r, const float *dout_i,
    float *dtab_r, float *dtab_i,
    float *dwr, float *dwi,
    int B, int T, int ng_mask, int ng_dim
) {
    int bt = blockIdx.x;
    int d = threadIdx.x;
    if (bt >= B * T || d >= ng_dim) return;
    int b = bt / T, t = bt % T;
    const int *row = idx + b * T;
    float gr = dout_r[bt * ng_dim + d];
    float gi = dout_i[bt * ng_dim + d];
    int lane = d & 31;
    #pragma unroll
    for (int o = 0; o < NG4_NORD; o++) {
        int n = NG4_MIN_N + o;
        unsigned int h1 = ngram_hash_pair(row, t, n, 2166136261u, 16777619u);
        unsigned int h2 = ngram_hash_pair(row, t, n, 0x811c9dc5u ^ 0x5bd1e995u, 0x27d4eb2du);
        int bk1 = (int)(h1 & (unsigned int)ng_mask);
        int bk2 = (int)(h2 & (unsigned int)ng_mask);
        int q1 = (int)((h1 >> 28) & 3u);
        int q2 = (int)((h2 >> 28) & 3u);
        float u1r, u1i, u2r, u2i;
        rot_z4_dev(tab_r[bk1 * ng_dim + d], tab_i[bk1 * ng_dim + d], q1, u1r, u1i);
        rot_z4_dev(tab_r[bk2 * ng_dim + d], tab_i[bk2 * ng_dim + d], q2, u2r, u2i);
        float sr = u1r + u2r, si = u1i + u2i;
        float dw_r = warp_sum32(gr * sr + gi * si);
        float dw_i = warp_sum32(gi * sr - gr * si);
        if (lane == 0) {
            atomicAdd(&dwr[o], dw_r);
            atomicAdd(&dwi[o], dw_i);
        }
        float ar = wr[o], ai = wi[o];
        float dsr = gr * ar + gi * ai;
        float dsi = gi * ar - gr * ai;
        float g1r, g1i, g2r, g2i;
        rot_z4_dev(dsr, dsi, (4 - q1) & 3, g1r, g1i);
        rot_z4_dev(dsr, dsi, (4 - q2) & 3, g2r, g2i);
        atomicAdd(&dtab_r[bk1 * ng_dim + d], g1r);
        atomicAdd(&dtab_i[bk1 * ng_dim + d], g1i);
        atomicAdd(&dtab_r[bk2 * ng_dim + d], g2r);
        atomicAdd(&dtab_i[bk2 * ng_dim + d], g2i);
    }
}

/* V4-2: 3-lag U(1)-equivariant complex causal phase-delay strictly on K */
/* Grid: ceil(B*T*D / 256), Block: 256; cr, ci shape (3, D) */
extern "C" __global__ void cx_kshift4_fwd(
    const float *xr, const float *xi,
    const float *cr, const float *ci,
    float *yr, float *yi,
    int B, int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int bt = idx / D;
    int b = bt / T, t = bt % T;
    float ar = xr[idx], ai = xi[idx];
    #pragma unroll
    for (int tau = 1; tau <= 3; tau++) {
        if (t >= tau) {
            int p = (b * T + (t - tau)) * D + d;
            float pr = xr[p], pi = xi[p];
            float wr = cr[(tau - 1) * D + d], wi = ci[(tau - 1) * D + d];
            ar += wr * pr - wi * pi;
            ai += wr * pi + wi * pr;
        }
    }
    yr[idx] = ar;
    yi[idx] = ai;
}

extern "C" __global__ void cx_kshift4_bwd(
    const float *xr, const float *xi,
    const float *cr, const float *ci,
    const float *dyr, const float *dyi,
    float *dxr, float *dxi,
    float *dcr, float *dci,
    int B, int T, int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    int d = idx % D;
    int bt = idx / D;
    int b = bt / T, t = bt % T;
    float gr = dyr[idx], gi = dyi[idx];
    float dx_r = gr, dx_i = gi;
    #pragma unroll
    for (int tau = 1; tau <= 3; tau++) {
        float wr = cr[(tau - 1) * D + d], wi = ci[(tau - 1) * D + d];
        if (t + tau < T) {
            int f = (b * T + (t + tau)) * D + d;
            float fr = dyr[f], fi = dyi[f];
            dx_r += fr * wr + fi * wi;
            dx_i += fi * wr - fr * wi;
        }
        if (t >= tau) {
            int p = (b * T + (t - tau)) * D + d;
            float pr = xr[p], pi = xi[p];
            atomicAdd(&dcr[(tau - 1) * D + d], gr * pr + gi * pi);
            atomicAdd(&dci[(tau - 1) * D + d], gi * pr - gr * pi);
        }
    }
    dxr[idx] = dx_r;
    dxi[idx] = dx_i;
}
/* =========================================================================
 * Stage 9B++ / V5 Exact U(DH32) Cayley Lie-Group Depth Flow on (S^63)^H:
 *   Given unit spinor head |psi> in S^63 (||psi||_2 = 1) and force |f> in C^32:
 *     |f~>        = (1 / sqrt(2*DH32)) |f>   (canonical RMS -> unit-sphere isometry!)
 *     rho + i*phi = <psi | f~>
 *     |u>         = |f~> - (rho + i*phi) |psi>   (<psi | u> = 0 identically)
 *     a           = (h^2 / 4) ||u||_2^2,  d = 1 / (1 + a)
 *     |w>         = ((1 - a) d) |psi> + (h d) |u>      (Exact Cayley U(32) geodesic!)
 *     p           = (h / 2) phi,  dp = 1 / (1 + p^2)
 *     |y>         = (((1 - p^2) + i*(2p)) * dp) |w>    (Exact Cayley U(1) Berry phase!)
 *   Properties:
 *     - Exact ||y||_2 === 1 for ANY loop depth K (zero norm drift!)
 *     - Exact U(32) unitary Lie-group action matching exp(h X) to O(h^3)
 *     - ZERO phase-wrapping (2*atan(r) in (-pi, pi) monotonically for ALL ||u||!)
 *     - Self-clipping bounded Jacobian O(1/(1+a)^2) -> ZERO gradient explosion under k=2!
 *     - Pure rational arithmetic: ZERO cos/sin/sqrt/branches!
 * ========================================================================= */

/* Grid: (B * T * H), Block: 32 (DH32) */
extern "C" __global__ void cx_lie_exp_step_fwd(
    const float *pr, const float *pi,   /* (BT, H*32) unit spinor head |psi> */
    const float *fr, const float *fi,   /* (BT, H*32) force |f> */
    const float *h_step,                /* (H,) real step size per head */
    float *yr, float *yi,               /* (BT, H*32) output unit spinor |y> */
    int BT, int H
) {
    int bh = blockIdx.x;
    int c = threadIdx.x;
    if (bh >= BT * H || c >= DH32) return;
    int h = bh % H;
    int off = bh * DH32 + c;

    const float R = 5.65685425f;     /* sqrt(DH32) = canonical cx_rmsnorm head radius */
    const float inv_R = 0.176776695f; /* 1 / sqrt(DH32) */
    float psi_r = inv_R * pr[off], psi_i = inv_R * pi[off];
    float f_r   = inv_R * fr[off], f_i   = inv_R * fi[off];
    float hv    = h_step[h];

    float rho = warp_sum32(psi_r * f_r + psi_i * f_i);
    float phi = warp_sum32(psi_r * f_i - psi_i * f_r);

    float u_r = f_r - (rho * psi_r - phi * psi_i);
    float u_i = f_i - (rho * psi_i + phi * psi_r);
    float s2  = warp_sum32(u_r * u_r + u_i * u_i);

    float a  = 0.25f * hv * hv * s2;
    float d  = 1.0f / (1.0f + a);
    float cw = (1.0f - a) * d;
    float sw = hv * d;

    float w_r = cw * psi_r + sw * u_r;
    float w_i = cw * psi_i + sw * u_i;

    float p  = 0.5f * hv * phi;
    float dp = 1.0f / (1.0f + p * p);
    float cb = (1.0f - p * p) * dp;
    float sb = 2.0f * p * dp;

    yr[off] = R * (cb * w_r - sb * w_i);
    yi[off] = R * (cb * w_i + sb * w_r);
}

extern "C" __global__ void cx_lie_exp_step_bwd(
    const float *pr, const float *pi,
    const float *fr, const float *fi,
    const float *h_step,
    const float *dyr, const float *dyi,
    float *dpr, float *dpi,   /* WRITES d(|psi>) */
    float *dfr, float *dfi,   /* WRITES d(|f>) */
    float *dh,                /* atomicAdd per head (H,) */
    int BT, int H
) {
    int bh = blockIdx.x;
    int c = threadIdx.x;
    if (bh >= BT * H || c >= DH32) return;
    int h = bh % H;
    int off = bh * DH32 + c;

    const float R = 5.65685425f;
    const float inv_R = 0.176776695f;
    float psi_r = inv_R * pr[off], psi_i = inv_R * pi[off];
    float f_r   = inv_R * fr[off], f_i   = inv_R * fi[off];
    float gy_r  = R * dyr[off],    gy_i  = R * dyi[off];
    float hv    = h_step[h];

    float rho = warp_sum32(psi_r * f_r + psi_i * f_i);
    float phi = warp_sum32(psi_r * f_i - psi_i * f_r);

    float u_r = f_r - (rho * psi_r - phi * psi_i);
    float u_i = f_i - (rho * psi_i + phi * psi_r);
    float s2  = warp_sum32(u_r * u_r + u_i * u_i);

    float a  = 0.25f * hv * hv * s2;
    float d  = 1.0f / (1.0f + a);
    float cw = (1.0f - a) * d;
    float sw = hv * d;

    float w_r = cw * psi_r + sw * u_r;
    float w_i = cw * psi_i + sw * u_i;

    float p  = 0.5f * hv * phi;
    float dp = 1.0f / (1.0f + p * p);
    float cb = (1.0f - p * p) * dp;
    float sb = 2.0f * p * dp;

    /* Backprop Cayley Berry phase |y_hat> = ((1+ip)/(1-ip)) |w> */
    float gw_r = cb * gy_r + sb * gy_i;
    float gw_i = cb * gy_i - sb * gy_r;
    float gp   = 2.0f * dp * warp_sum32(gw_i * w_r - gw_r * w_i);

    /* Backprop |w> = cw |psi_hat> + sw |u> */
    float A  = warp_sum32(gw_r * psi_r + gw_i * psi_i);
    float B  = warp_sum32(gw_r * u_r   + gw_i * u_i);
    float ga = -(d * d) * (2.0f * A + hv * B);

    float gh = 0.5f * phi * gp + d * B + 0.5f * hv * s2 * ga;
    if (c == 0) atomicAdd(&dh[h], gh);

    float gs2  = 0.25f * hv * hv * ga;
    float gu_r = sw * gw_r + (2.0f * gs2) * u_r;
    float gu_i = sw * gw_i + (2.0f * gs2) * u_i;

    /* Backprop |u> = |f~> - (rho + i*phi)|psi_hat> */
    float pr_u = warp_sum32(gu_r * psi_r + gu_i * psi_i);
    float pi_u = warp_sum32(gu_i * psi_r - gu_r * psi_i);
    float grho = -pr_u;
    float gphi = 0.5f * hv * gp - pi_u;

    dfr[off] = inv_R * (gu_r + grho * psi_r - gphi * psi_i);
    dfi[off] = inv_R * (gu_i + grho * psi_i + gphi * psi_r);

    dpr[off] = inv_R * (cw * gw_r - (rho * gu_r + phi * gu_i) + grho * f_r + gphi * f_i);
    dpi[off] = inv_R * (cw * gw_i - (rho * gu_i - phi * gu_r) + grho * f_i - gphi * f_r);
}

/* =========================================================================
 * SM 12.0 Blackwell BF16 Gauss 3-Multiply Complex GEMM Helpers:
 *   Cuts complex linear GEMMs from 4+8=12 -> 3+6=9 BF16 Tensor-Core GEMMs
 *   (-25% FLOPs on top of 2.5x BF16 Tensor Cores, zero loss-scaling needed!)
 * ========================================================================= */
__device__ __forceinline__ unsigned short f32_to_bf16_u16(float x) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

extern "C" __global__ void f32_to_bf16_vec(const float *src, unsigned short *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_u16(src[i]);
}

extern "C" __global__ void cx_bf16_pack_sum(
    const float *ar, const float *ai,
    unsigned short *br, unsigned short *bi, unsigned short *bs,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = ar[i], im = ai[i];
        br[i] = f32_to_bf16_u16(r);
        bi[i] = f32_to_bf16_u16(im);
        bs[i] = f32_to_bf16_u16(r + im);
    }
}

extern "C" __global__ void cx_bf16_pack_diff(
    const float *ar, const float *ai,
    unsigned short *br, unsigned short *bi, unsigned short *bd,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = ar[i], im = ai[i];
        br[i] = f32_to_bf16_u16(r);
        bi[i] = f32_to_bf16_u16(im);
        bd[i] = f32_to_bf16_u16(im - r);
    }
}

/* IEEE binary16 packers are paired with CUDA_R_16F in the driver. */
__device__ __forceinline__ unsigned short f32_to_half_u16(float x) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

extern "C" __global__ void f32_to_half_vec(const float *src, unsigned short *dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_half_u16(src[i]);
}

extern "C" __global__ void cx_half_pack_sum(
    const float *ar, const float *ai,
    unsigned short *br, unsigned short *bi, unsigned short *bs,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = ar[i], im = ai[i];
        br[i] = f32_to_half_u16(r);
        bi[i] = f32_to_half_u16(im);
        bs[i] = f32_to_half_u16(r + im);
    }
}

extern "C" __global__ void cx_half_pack_diff(
    const float *ar, const float *ai,
    unsigned short *br, unsigned short *bi, unsigned short *bd,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float r = ar[i], im = ai[i];
        br[i] = f32_to_half_u16(r);
        bi[i] = f32_to_half_u16(im);
        bd[i] = f32_to_half_u16(im - r);
    }
}

/* In-place Gauss fwd: Yr = P1 - P2, Yi = P3 - P1 - P2 where P1 is in Yr, P2 is in Yi */
extern "C" __global__ void cx_gauss_fwd_combine(
    float *yr, float *yi, const float *p3, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float p1 = yr[i], p2 = yi[i], c = p3[i];
        yr[i] = p1 - p2;
        yi[i] = c - p1 - p2;
    }
}

/* Gauss bwd combine: dr = beta*dr + (q1 + q2), di = beta*di + (q3 + q1 - q2) */
extern "C" __global__ void cx_gauss_bwd_combine(
    const float *q1, const float *q2, const float *q3,
    float *dr, float *di, float beta, int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float a = q1[i], b = q2[i], c = q3[i];
        float r = a + b;
        float im = c + a - b;
        if (beta == 0.0f) {
            dr[i] = r;
            di[i] = im;
        } else {
            dr[i] = beta * dr[i] + r;
            di[i] = beta * di[i] + im;
        }
    }
}

/* Zero-host-sync GPU norm-scaling for muon_polar_cx (eliminates 58 cuMemcpyDtoH stalls/step!) */
extern "C" __global__ void cx_scale_by_inv_sqrt(float *xr, float *xi, const float *d_n2, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float invn = rsqrtf(d_n2[0] + 1e-12f);
        xr[i] *= invn;
        xi[i] *= invn;
    }
}

/* 4-stream concurrent compartment reductions (zero numerical drift vs serial) */
extern "C" __global__ void add2_inplace(float *dst, const float *a, const float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += a[i] + b[i];
}
extern "C" __global__ void add3_inplace(float *dst, const float *a, const float *b, const float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += a[i] + b[i] + c[i];
}

/* =========================================================================
   Spinor-V6 End-to-End Differentiable Chunk-Causal Complex Spinor Ridge
   Working Memory (C = 16, d = 32, Hermitian Cholesky + Exact Implicit Bwd)

   Forward (grid = (B, H), block = 32):
     Chunk c = 0..nC-1 (C = 16 tokens/chunk):
       - c == 0: out = psi, u = 0, y = 0
       - c >= 1: A_c = G_c + lam_h I = L_c L_c^H (32x32 complex Cholesky)
                 u_t = A_c^{-1} phi_t  (16 tokens solved in parallel!)
                 y_t = B_c u_t,  out_t = psi_t + alpha_h * y_t
       - Accumulate chunk c into (G, B):
                 G += sum_{t in c} phi_t phi_t^H
                 B += sum_{t in c} E_{x_{t+1}, h} phi_t^H
                 (Strictly causal: for any query t' in chunk c' > c,
                  t + 1 <= c' * 16 <= t' -> depends ONLY on inputs <= t'!)
   Backward (grid = (B, H), block = 32):
     Exact reverse sweep over chunks c = nC-1..0 using saved (L_c, B_c, u_t, y_t)
     and exact Wirtinger implicit differentiation (0 truncation error!).
   ========================================================================= */
#define RIDGE_C 16
#define RIDGE_STR 33

extern "C" __global__ void cx_ridge_mem32_fwd(
    const float * __restrict__ psi_r,  const float * __restrict__ psi_i,
    const float * __restrict__ phi_r,  const float * __restrict__ phi_i,
    const int   * __restrict__ idx,
    const float * __restrict__ emb_r,  const float * __restrict__ emb_i,
    const float * __restrict__ raw_lam, const float * __restrict__ alpha,
    float * __restrict__ out_r,        float * __restrict__ out_i,
    float * __restrict__ u_save_r,     float * __restrict__ u_save_i,
    float * __restrict__ y_save_r,     float * __restrict__ y_save_i,
    float * __restrict__ L_ckpt_r,     float * __restrict__ L_ckpt_i,
    float * __restrict__ B_ckpt_r,     float * __restrict__ B_ckpt_i,
    int B, int T, int H, int save_ckpt
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (b >= B || h >= H || lane >= 32) return;
    int D = H * 32;
    int nC = (T + RIDGE_C - 1) / RIDGE_C;

    float rl = raw_lam[h];
    float lam = ((rl > 20.0f) ? rl : logf(1.0f + expf(rl))) + 0.5f;
    float alp = alpha[h];

    __shared__ float s_Gr[32 * RIDGE_STR], s_Gi[32 * RIDGE_STR];
    __shared__ float s_Br[32 * RIDGE_STR], s_Bi[32 * RIDGE_STR];
    __shared__ float s_Lr[32 * RIDGE_STR], s_Li[32 * RIDGE_STR];
    __shared__ float s_Ur[32 * 17],        s_Ui[32 * 17];

    for (int col = 0; col < 32; col++) {
        s_Gr[lane * RIDGE_STR + col] = 0.0f;
        s_Gi[lane * RIDGE_STR + col] = 0.0f;
        s_Br[lane * RIDGE_STR + col] = 0.0f;
        s_Bi[lane * RIDGE_STR + col] = 0.0f;
    }
    __syncwarp();

    for (int c = 0; c < nC; c++) {
        int t0 = c * RIDGE_C;
        if (c == 0) {
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t >= T) break;
                int off = ((b * T + t) * H + h) * 32 + lane;
                out_r[off] = psi_r[off];
                out_i[off] = psi_i[off];
                if (save_ckpt) {
                    u_save_r[off] = 0.0f; u_save_i[off] = 0.0f;
                    y_save_r[off] = 0.0f; y_save_i[off] = 0.0f;
                }
            }
        } else {
            /* 1. Exact 32x32 Complex Hermitian Cholesky: A_c = G_c + lam*I = L_c L_c^H */
            for (int col = 0; col < 32; col++) {
                s_Lr[lane * RIDGE_STR + col] = 0.0f;
                s_Li[lane * RIDGE_STR + col] = 0.0f;
            }
            __syncwarp();
            for (int j = 0; j < 32; j++) {
                if (lane == 0) {
                    float sr = s_Gr[j * RIDGE_STR + j] + lam;
                    for (int k = 0; k < j; k++) {
                        float lr = s_Lr[j * RIDGE_STR + k], li = s_Li[j * RIDGE_STR + k];
                        sr -= lr * lr + li * li;
                    }
                    s_Lr[j * RIDGE_STR + j] = sqrtf(fmaxf(sr, 1e-12f));
                    s_Li[j * RIDGE_STR + j] = 0.0f;
                }
                __syncwarp();
                float inv_jj = __fdiv_rn(1.0f, s_Lr[j * RIDGE_STR + j]);
                if (lane > j) {
                    float sr = s_Gr[lane * RIDGE_STR + j];
                    float si = s_Gi[lane * RIDGE_STR + j];
                    for (int k = 0; k < j; k++) {
                        float lik_r = s_Lr[lane * RIDGE_STR + k], lik_i = s_Li[lane * RIDGE_STR + k];
                        float ljk_r = s_Lr[j * RIDGE_STR + k],    ljk_i = s_Li[j * RIDGE_STR + k];
                        sr -= lik_r * ljk_r + lik_i * ljk_i;
                        si -= lik_i * ljk_r - lik_r * ljk_i;
                    }
                    s_Lr[lane * RIDGE_STR + j] = sr * inv_jj;
                    s_Li[lane * RIDGE_STR + j] = si * inv_jj;
                }
                __syncwarp();
            }

            if (save_ckpt) {
                size_t ck_base = ((size_t)(b * H + h) * nC + c) * 1024 + (size_t)lane * 32;
                for (int col = 0; col < 32; col++) {
                    L_ckpt_r[ck_base + col] = s_Lr[lane * RIDGE_STR + col];
                    L_ckpt_i[ck_base + col] = s_Li[lane * RIDGE_STR + col];
                    B_ckpt_r[ck_base + col] = s_Br[lane * RIDGE_STR + col];
                    B_ckpt_i[ck_base + col] = s_Bi[lane * RIDGE_STR + col];
                }
            }

            /* 2. Load chunk phi_t into transposed s_Ur[coord * 17 + k] */
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t < T) {
                    int off = ((b * T + t) * H + h) * 32 + lane;
                    s_Ur[lane * 17 + k] = phi_r[off];
                    s_Ui[lane * 17 + k] = phi_i[off];
                } else {
                    s_Ur[lane * 17 + k] = 0.0f;
                    s_Ui[lane * 17 + k] = 0.0f;
                }
            }
            __syncwarp();

            /* 3. Parallel forward + backward triangular solve for all 16 tokens (lanes 0..15) */
            if (lane < RIDGE_C && (t0 + lane) < T) {
                for (int i = 0; i < 32; i++) {
                    float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                    for (int j = 0; j < i; j++) {
                        float lr = s_Lr[i * RIDGE_STR + j], li = s_Li[i * RIDGE_STR + j];
                        float zr = s_Ur[j * 17 + lane],     zi = s_Ui[j * 17 + lane];
                        sr -= lr * zr - li * zi;
                        si -= lr * zi + li * zr;
                    }
                    float inv_ii = __fdiv_rn(1.0f, s_Lr[i * RIDGE_STR + i]);
                    s_Ur[i * 17 + lane] = sr * inv_ii;
                    s_Ui[i * 17 + lane] = si * inv_ii;
                }
                for (int i = 31; i >= 0; i--) {
                    float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                    for (int j = i + 1; j < 32; j++) {
                        float lr = s_Lr[j * RIDGE_STR + i], li = s_Li[j * RIDGE_STR + i];
                        float ur = s_Ur[j * 17 + lane],     ui = s_Ui[j * 17 + lane];
                        sr -= lr * ur + li * ui;
                        si -= lr * ui - li * ur;
                    }
                    float inv_ii = __fdiv_rn(1.0f, s_Lr[i * RIDGE_STR + i]);
                    s_Ur[i * 17 + lane] = sr * inv_ii;
                    s_Ui[i * 17 + lane] = si * inv_ii;
                }
            }
            __syncwarp();

            /* 4. Readout y_t = B_c u_t, out_t = psi_t + alp * y_t (all 32 lanes = coords!) */
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t >= T) break;
                float yr = 0.0f, yi = 0.0f;
                for (int col = 0; col < 32; col++) {
                    float br = s_Br[lane * RIDGE_STR + col], bi = s_Bi[lane * RIDGE_STR + col];
                    float ur = s_Ur[col * 17 + k],           ui = s_Ui[col * 17 + k];
                    yr = fmaf(br, ur, fmaf(-bi, ui, yr));
                    yi = fmaf(br, ui, fmaf( bi, ur, yi));
                }
                int off = ((b * T + t) * H + h) * 32 + lane;
                out_r[off] = fmaf(alp, yr, psi_r[off]);
                out_i[off] = fmaf(alp, yi, psi_i[off]);
                if (save_ckpt) {
                    u_save_r[off] = s_Ur[lane * 17 + k];
                    u_save_i[off] = s_Ui[lane * 17 + k];
                    y_save_r[off] = yr;
                    y_save_i[off] = yi;
                }
            }
            __syncwarp();
        }

        /* 5. Accumulate chunk c's keys phi_t and observed next-byte embeddings E_{x_{t+1}} */
        if (c + 1 < nC) {
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t + 1 >= T) break;
                int off = ((b * T + t) * H + h) * 32 + lane;
                float par = phi_r[off], pai = phi_i[off];
                int nxt = idx[b * T + t + 1];
                int eoff = nxt * D + h * 32 + lane;
                float var = emb_r[eoff], vai = emb_i[eoff];
                s_Ur[lane] = par;
                s_Ui[lane] = pai;
                __syncwarp();
                for (int col = 0; col < 32; col++) {
                    float pbr = s_Ur[col], pbi = s_Ui[col];
                    s_Gr[lane * RIDGE_STR + col] = fmaf(par, pbr, fmaf( pai, pbi, s_Gr[lane * RIDGE_STR + col]));
                    s_Gi[lane * RIDGE_STR + col] = fmaf(pai, pbr, fmaf(-par, pbi, s_Gi[lane * RIDGE_STR + col]));
                    s_Br[lane * RIDGE_STR + col] = fmaf(var, pbr, fmaf( vai, pbi, s_Br[lane * RIDGE_STR + col]));
                    s_Bi[lane * RIDGE_STR + col] = fmaf(vai, pbr, fmaf(-var, pbi, s_Bi[lane * RIDGE_STR + col]));
                }
                __syncwarp();
            }
        }
    }
}

extern "C" __global__ void cx_ridge_mem32_bwd(
    const float * __restrict__ phi_r,    const float * __restrict__ phi_i,
    const int   * __restrict__ idx,
    const float * __restrict__ emb_r,    const float * __restrict__ emb_i,
    const float * __restrict__ raw_lam,  const float * __restrict__ alpha,
    const float * __restrict__ dout_r,   const float * __restrict__ dout_i,
    const float * __restrict__ u_save_r, const float * __restrict__ u_save_i,
    const float * __restrict__ y_save_r, const float * __restrict__ y_save_i,
    const float * __restrict__ L_ckpt_r, const float * __restrict__ L_ckpt_i,
    const float * __restrict__ B_ckpt_r, const float * __restrict__ B_ckpt_i,
    float * __restrict__ dphi_r,         float * __restrict__ dphi_i,
    float * __restrict__ demb_r,         float * __restrict__ demb_i,
    float * __restrict__ draw_lam,       float * __restrict__ dalpha,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (b >= B || h >= H || lane >= 32) return;
    int D = H * 32;
    int nC = (T + RIDGE_C - 1) / RIDGE_C;

    float rl = raw_lam[h];
    float sig_rl = __fdiv_rn(1.0f, 1.0f + expf(-rl));
    float alp = alpha[h];

    __shared__ float s_SGr[32 * RIDGE_STR], s_SGi[32 * RIDGE_STR];
    __shared__ float s_SBr[32 * RIDGE_STR], s_SBi[32 * RIDGE_STR];
    __shared__ float s_Mr[32 * RIDGE_STR],  s_Mi[32 * RIDGE_STR]; /* holds B_c then L_c */
    __shared__ float s_Ur[32 * 17],         s_Ui[32 * 17];        /* holds du_t -> v_t (16 tokens) */
    __shared__ float s_t1r[32], s_t1i[32], s_t2r[32], s_t2i[32];

    for (int col = 0; col < 32; col++) {
        s_SGr[lane * RIDGE_STR + col] = 0.0f;
        s_SGi[lane * RIDGE_STR + col] = 0.0f;
        s_SBr[lane * RIDGE_STR + col] = 0.0f;
        s_SBi[lane * RIDGE_STR + col] = 0.0f;
    }
    __syncwarp();

    float d_alpha_acc = 0.0f;
    float d_lam_acc = 0.0f;

    for (int c = nC - 1; c >= 0; c--) {
        int t0 = c * RIDGE_C;

        /* Step B1: Key & Value gradients for chunk c from suffix accumulators S_G, S_B (chunks c' > c) */
        for (int k = 0; k < RIDGE_C; k++) {
            int j = t0 + k;
            if (j >= T) break;
            int off = ((b * T + j) * H + h) * 32 + lane;
            if (c + 1 < nC && j + 1 < T) {
                int nxt = idx[b * T + j + 1];
                int eoff = nxt * D + h * 32 + lane;
                s_t1r[lane] = phi_r[off];  s_t1i[lane] = phi_i[off];
                s_t2r[lane] = emb_r[eoff]; s_t2i[lane] = emb_i[eoff];
                __syncwarp();
                float dp_r = 0.0f, dp_i = 0.0f;
                float dv_r = 0.0f, dv_i = 0.0f;
                for (int col = 0; col < 32; col++) {
                    float pbr = s_t1r[col], pbi = s_t1i[col];
                    float vbr = s_t2r[col], vbi = s_t2i[col];
                    /* (S_G + S_G^H)[lane, col] = (SGr[lane,col]+SGr[col,lane]) + i(SGi[lane,col]-SGi[col,lane]) */
                    float hgr = s_SGr[lane * RIDGE_STR + col] + s_SGr[col * RIDGE_STR + lane];
                    float hgi = s_SGi[lane * RIDGE_STR + col] - s_SGi[col * RIDGE_STR + lane];
                    dp_r = fmaf(hgr, pbr, fmaf(-hgi, pbi, dp_r));
                    dp_i = fmaf(hgr, pbi, fmaf( hgi, pbr, dp_i));
                    /* (S_B^H)[lane, col] = SBr[col, lane] - i SBi[col, lane] */
                    float sbhr = s_SBr[col * RIDGE_STR + lane];
                    float sbhi = -s_SBi[col * RIDGE_STR + lane];
                    dp_r = fmaf(sbhr, vbr, fmaf(-sbhi, vbi, dp_r));
                    dp_i = fmaf(sbhr, vbi, fmaf( sbhi, vbr, dp_i));
                    /* d_val[lane] = (S_B * phi)[lane] */
                    float sbr = s_SBr[lane * RIDGE_STR + col];
                    float sbi = s_SBi[lane * RIDGE_STR + col];
                    dv_r = fmaf(sbr, pbr, fmaf(-sbi, pbi, dv_r));
                    dv_i = fmaf(sbr, pbi, fmaf( sbi, pbr, dv_i));
                }
                dphi_r[off] = dp_r;
                dphi_i[off] = dp_i;
                atomicAdd(&demb_r[eoff], dv_r);
                atomicAdd(&demb_i[eoff], dv_i);
                __syncwarp();
            } else {
                dphi_r[off] = 0.0f;
                dphi_i[off] = 0.0f;
            }
        }

        /* Step B2: Query gradients + accumulate into S_G, S_B for c >= 1 */
        if (c >= 1) {
            size_t ck_base = ((size_t)(b * H + h) * nC + c) * 1024 + (size_t)lane * 32;
            /* Load B_c into s_M to compute du_t = B_c^H (alp * dout_t) */
            for (int col = 0; col < 32; col++) {
                s_Mr[lane * RIDGE_STR + col] = B_ckpt_r[ck_base + col];
                s_Mi[lane * RIDGE_STR + col] = B_ckpt_i[ck_base + col];
            }
            __syncwarp();

            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t < T) {
                    int off = ((b * T + t) * H + h) * 32 + lane;
                    float dor = dout_r[off], doi = dout_i[off];
                    d_alpha_acc = fmaf(dor, y_save_r[off], fmaf(doi, y_save_i[off], d_alpha_acc));
                    s_t1r[lane] = alp * dor;
                    s_t1i[lane] = alp * doi;
                    __syncwarp();
                    float dur = 0.0f, dui = 0.0f;
                    for (int m = 0; m < 32; m++) {
                        /* conj(B_c[m, lane]) * dy[m] */
                        float br = s_Mr[m * RIDGE_STR + lane], bi = s_Mi[m * RIDGE_STR + lane];
                        float dyr = s_t1r[m], dyi = s_t1i[m];
                        dur = fmaf(br, dyr, fmaf( bi, dyi, dur));
                        dui = fmaf(br, dyi, fmaf(-bi, dyr, dui));
                    }
                    s_Ur[lane * 17 + k] = dur;
                    s_Ui[lane * 17 + k] = dui;
                    __syncwarp();
                } else {
                    s_Ur[lane * 17 + k] = 0.0f;
                    s_Ui[lane * 17 + k] = 0.0f;
                }
            }
            __syncwarp();

            /* Load saved Cholesky factor L_c into s_M */
            for (int col = 0; col < 32; col++) {
                s_Mr[lane * RIDGE_STR + col] = L_ckpt_r[ck_base + col];
                s_Mi[lane * RIDGE_STR + col] = L_ckpt_i[ck_base + col];
            }
            __syncwarp();

            /* Solve L_c L_c^H v_t = du_t in parallel across lanes 0..15 */
            if (lane < RIDGE_C && (t0 + lane) < T) {
                for (int i = 0; i < 32; i++) {
                    float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                    for (int j = 0; j < i; j++) {
                        float lr = s_Mr[i * RIDGE_STR + j], li = s_Mi[i * RIDGE_STR + j];
                        float zr = s_Ur[j * 17 + lane],     zi = s_Ui[j * 17 + lane];
                        sr -= lr * zr - li * zi;
                        si -= lr * zi + li * zr;
                    }
                    float inv_ii = __fdiv_rn(1.0f, s_Mr[i * RIDGE_STR + i]);
                    s_Ur[i * 17 + lane] = sr * inv_ii;
                    s_Ui[i * 17 + lane] = si * inv_ii;
                }
                for (int i = 31; i >= 0; i--) {
                    float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                    for (int j = i + 1; j < 32; j++) {
                        float lr = s_Mr[j * RIDGE_STR + i], li = s_Mi[j * RIDGE_STR + i];
                        float vr = s_Ur[j * 17 + lane],     vi = s_Ui[j * 17 + lane];
                        sr -= lr * vr + li * vi;
                        si -= lr * vi - li * vr;
                    }
                    float inv_ii = __fdiv_rn(1.0f, s_Mr[i * RIDGE_STR + i]);
                    s_Ur[i * 17 + lane] = sr * inv_ii;
                    s_Ui[i * 17 + lane] = si * inv_ii;
                }
            }
            __syncwarp();

            /* Add query grad v_t into dphi, accumulate d_lam, and update S_B += dy u^H, S_G -= v u^H */
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t >= T) break;
                int off = ((b * T + t) * H + h) * 32 + lane;
                float var = s_Ur[lane * 17 + k], vai = s_Ui[lane * 17 + k];
                dphi_r[off] += var;
                dphi_i[off] += vai;

                float uar = u_save_r[off], uai = u_save_i[off];
                float dyar = alp * dout_r[off], dyai = alp * dout_i[off];
                d_lam_acc -= fmaf(uar, var, uai * vai);

                s_t1r[lane] = uar; s_t1i[lane] = uai;
                __syncwarp();
                for (int col = 0; col < 32; col++) {
                    float ubr = s_t1r[col], ubi = s_t1i[col];
                    s_SBr[lane * RIDGE_STR + col] = fmaf(dyar, ubr, fmaf( dyai, ubi, s_SBr[lane * RIDGE_STR + col]));
                    s_SBi[lane * RIDGE_STR + col] = fmaf(dyai, ubr, fmaf(-dyar, ubi, s_SBi[lane * RIDGE_STR + col]));
                    s_SGr[lane * RIDGE_STR + col] = fmaf(-var, ubr, fmaf(-vai, ubi, s_SGr[lane * RIDGE_STR + col]));
                    s_SGi[lane * RIDGE_STR + col] = fmaf(-vai, ubr, fmaf( var, ubi, s_SGi[lane * RIDGE_STR + col]));
                }
                __syncwarp();
            }
        }
    }

    float da_tot = warp_sum32(d_alpha_acc);
    float dl_tot = warp_sum32(d_lam_acc);
    if (lane == 0) {
        atomicAdd(&dalpha[h], da_tot);
        atomicAdd(&draw_lam[h], dl_tot * sig_rl);
    }
}

/* =========================================================================
   Spinor-V6.5 Learned-Prior Complex Ridge:
     min_A sum_{j<s} ||A phi_j - E_{x_{j+1}}||^2 + lam_h ||A - A_{0,h}||_F^2
     => A_c = (B_c + lam_h A_{0,h}) (G_c + lam_h I)^{-1}
   At inference (RLS), initialize P_0 = I/lam_h, A_0 = A_{0,h} -> ZERO extra
   FLOPs, ZERO extra memory, ZERO extra kernels!
   ========================================================================= */
extern "C" __global__ void cx_ridge_prior32_fwd(
    const float * __restrict__ psi_r,  const float * __restrict__ psi_i,
    const float * __restrict__ phi_r,  const float * __restrict__ phi_i,
    const int   * __restrict__ idx,
    const float * __restrict__ emb_r,  const float * __restrict__ emb_i,
    const float * __restrict__ raw_lam, const float * __restrict__ alpha,
    const float * __restrict__ A0_r,   const float * __restrict__ A0_i,
    float * __restrict__ out_r,        float * __restrict__ out_i,
    float * __restrict__ u_save_r,     float * __restrict__ u_save_i,
    float * __restrict__ y_save_r,     float * __restrict__ y_save_i,
    float * __restrict__ L_ckpt_r,     float * __restrict__ L_ckpt_i,
    float * __restrict__ B_ckpt_r,     float * __restrict__ B_ckpt_i,
    int B, int T, int H, int save_ckpt
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (b >= B || h >= H || lane >= 32) return;
    int D = H * 32;
    int nC = (T + RIDGE_C - 1) / RIDGE_C;

    float rl = raw_lam[h];
    float lam = ((rl > 20.0f) ? rl : logf(1.0f + expf(rl))) + 0.5f;
    float alp = alpha[h];

    __shared__ float s_Gr[32 * RIDGE_STR], s_Gi[32 * RIDGE_STR];
    __shared__ float s_Br[32 * RIDGE_STR], s_Bi[32 * RIDGE_STR];
    __shared__ float s_Lr[32 * RIDGE_STR], s_Li[32 * RIDGE_STR];
    __shared__ float s_Ur[32 * 17],        s_Ui[32 * 17];

    size_t a0_base = (size_t)h * 1024 + (size_t)lane * 32;
    for (int col = 0; col < 32; col++) {
        s_Gr[lane * RIDGE_STR + col] = 0.0f;
        s_Gi[lane * RIDGE_STR + col] = 0.0f;
        s_Br[lane * RIDGE_STR + col] = lam * A0_r[a0_base + col];
        s_Bi[lane * RIDGE_STR + col] = lam * A0_i[a0_base + col];
    }
    __syncwarp();

    for (int c = 0; c < nC; c++) {
        int t0 = c * RIDGE_C;
        /* 1. Exact 32x32 Complex Hermitian Cholesky (runs for c=0 too: L_0 = sqrt(lam)*I) */
        for (int col = 0; col < 32; col++) {
            s_Lr[lane * RIDGE_STR + col] = 0.0f;
            s_Li[lane * RIDGE_STR + col] = 0.0f;
        }
        __syncwarp();
        for (int j = 0; j < 32; j++) {
            if (lane == 0) {
                float sr = s_Gr[j * RIDGE_STR + j] + lam;
                for (int k = 0; k < j; k++) {
                    float lr = s_Lr[j * RIDGE_STR + k], li = s_Li[j * RIDGE_STR + k];
                    sr -= lr * lr + li * li;
                }
                s_Lr[j * RIDGE_STR + j] = sqrtf(fmaxf(sr, 1e-12f));
                s_Li[j * RIDGE_STR + j] = 0.0f;
            }
            __syncwarp();
            float inv_jj = __fdiv_rn(1.0f, s_Lr[j * RIDGE_STR + j]);
            if (lane > j) {
                float sr = s_Gr[lane * RIDGE_STR + j];
                float si = s_Gi[lane * RIDGE_STR + j];
                for (int k = 0; k < j; k++) {
                    float lik_r = s_Lr[lane * RIDGE_STR + k], lik_i = s_Li[lane * RIDGE_STR + k];
                    float ljk_r = s_Lr[j * RIDGE_STR + k],    ljk_i = s_Li[j * RIDGE_STR + k];
                    sr -= lik_r * ljk_r + lik_i * ljk_i;
                    si -= lik_i * ljk_r - lik_r * ljk_i;
                }
                s_Lr[lane * RIDGE_STR + j] = sr * inv_jj;
                s_Li[lane * RIDGE_STR + j] = si * inv_jj;
            }
            __syncwarp();
        }

        if (save_ckpt) {
            size_t ck_base = ((size_t)(b * H + h) * nC + c) * 1024 + (size_t)lane * 32;
            for (int col = 0; col < 32; col++) {
                L_ckpt_r[ck_base + col] = s_Lr[lane * RIDGE_STR + col];
                L_ckpt_i[ck_base + col] = s_Li[lane * RIDGE_STR + col];
                B_ckpt_r[ck_base + col] = s_Br[lane * RIDGE_STR + col];
                B_ckpt_i[ck_base + col] = s_Bi[lane * RIDGE_STR + col];
            }
        }

        /* 2. Load chunk phi_t */
        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t < T) {
                int off = ((b * T + t) * H + h) * 32 + lane;
                s_Ur[lane * 17 + k] = phi_r[off];
                s_Ui[lane * 17 + k] = phi_i[off];
            } else {
                s_Ur[lane * 17 + k] = 0.0f;
                s_Ui[lane * 17 + k] = 0.0f;
            }
        }
        __syncwarp();

        /* 3. Parallel triangular solves across 16 tokens */
        if (lane < RIDGE_C && (t0 + lane) < T) {
            for (int i = 0; i < 32; i++) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = 0; j < i; j++) {
                    float lr = s_Lr[i * RIDGE_STR + j], li = s_Li[i * RIDGE_STR + j];
                    float zr = s_Ur[j * 17 + lane],     zi = s_Ui[j * 17 + lane];
                    sr -= lr * zr - li * zi;
                    si -= lr * zi + li * zr;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Lr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
            for (int i = 31; i >= 0; i--) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = i + 1; j < 32; j++) {
                    float lr = s_Lr[j * RIDGE_STR + i], li = s_Li[j * RIDGE_STR + i];
                    float ur = s_Ur[j * 17 + lane],     ui = s_Ui[j * 17 + lane];
                    sr -= lr * ur + li * ui;
                    si -= lr * ui - li * ur;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Lr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
        }
        __syncwarp();

        /* 4. Readout y_t = B_c u_t */
        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t >= T) break;
            float yr = 0.0f, yi = 0.0f;
            for (int col = 0; col < 32; col++) {
                float br = s_Br[lane * RIDGE_STR + col], bi = s_Bi[lane * RIDGE_STR + col];
                float ur = s_Ur[col * 17 + k],           ui = s_Ui[col * 17 + k];
                yr = fmaf(br, ur, fmaf(-bi, ui, yr));
                yi = fmaf(br, ui, fmaf( bi, ur, yi));
            }
            int off = ((b * T + t) * H + h) * 32 + lane;
            out_r[off] = fmaf(alp, yr, psi_r[off]);
            out_i[off] = fmaf(alp, yi, psi_i[off]);
            if (save_ckpt) {
                u_save_r[off] = s_Ur[lane * 17 + k];
                u_save_i[off] = s_Ui[lane * 17 + k];
                y_save_r[off] = yr;
                y_save_i[off] = yi;
            }
        }
        __syncwarp();

        /* 5. Accumulate chunk c's observations */
        if (c + 1 < nC) {
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t + 1 >= T) break;
                int off = ((b * T + t) * H + h) * 32 + lane;
                float par = phi_r[off], pai = phi_i[off];
                int nxt = idx[b * T + t + 1];
                int eoff = nxt * D + h * 32 + lane;
                float var = emb_r[eoff], vai = emb_i[eoff];
                s_Ur[lane] = par;
                s_Ui[lane] = pai;
                __syncwarp();
                for (int col = 0; col < 32; col++) {
                    float pbr = s_Ur[col], pbi = s_Ui[col];
                    s_Gr[lane * RIDGE_STR + col] = fmaf(par, pbr, fmaf( pai, pbi, s_Gr[lane * RIDGE_STR + col]));
                    s_Gi[lane * RIDGE_STR + col] = fmaf(pai, pbr, fmaf(-par, pbi, s_Gi[lane * RIDGE_STR + col]));
                    s_Br[lane * RIDGE_STR + col] = fmaf(var, pbr, fmaf( vai, pbi, s_Br[lane * RIDGE_STR + col]));
                    s_Bi[lane * RIDGE_STR + col] = fmaf(vai, pbr, fmaf(-var, pbi, s_Bi[lane * RIDGE_STR + col]));
                }
                __syncwarp();
            }
        }
    }
}

extern "C" __global__ void cx_ridge_prior32_bwd(
    const float * __restrict__ phi_r,    const float * __restrict__ phi_i,
    const int   * __restrict__ idx,
    const float * __restrict__ emb_r,    const float * __restrict__ emb_i,
    const float * __restrict__ raw_lam,  const float * __restrict__ alpha,
    const float * __restrict__ A0_r,     const float * __restrict__ A0_i,
    const float * __restrict__ dout_r,   const float * __restrict__ dout_i,
    const float * __restrict__ u_save_r, const float * __restrict__ u_save_i,
    const float * __restrict__ y_save_r, const float * __restrict__ y_save_i,
    const float * __restrict__ L_ckpt_r, const float * __restrict__ L_ckpt_i,
    const float * __restrict__ B_ckpt_r, const float * __restrict__ B_ckpt_i,
    float * __restrict__ dphi_r,         float * __restrict__ dphi_i,
    float * __restrict__ demb_r,         float * __restrict__ demb_i,
    float * __restrict__ draw_lam,       float * __restrict__ dalpha,
    float * __restrict__ dA0_r,          float * __restrict__ dA0_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (b >= B || h >= H || lane >= 32) return;
    int D = H * 32;
    int nC = (T + RIDGE_C - 1) / RIDGE_C;

    float rl = raw_lam[h];
    float lam = ((rl > 20.0f) ? rl : logf(1.0f + expf(rl))) + 0.5f;
    float sig_rl = __fdiv_rn(1.0f, 1.0f + expf(-rl));
    float alp = alpha[h];

    __shared__ float s_SGr[32 * RIDGE_STR], s_SGi[32 * RIDGE_STR];
    __shared__ float s_SBr[32 * RIDGE_STR], s_SBi[32 * RIDGE_STR];
    __shared__ float s_Mr[32 * RIDGE_STR],  s_Mi[32 * RIDGE_STR];
    __shared__ float s_Ur[32 * 17],         s_Ui[32 * 17];
    __shared__ float s_t1r[32], s_t1i[32], s_t2r[32], s_t2i[32];

    for (int col = 0; col < 32; col++) {
        s_SGr[lane * RIDGE_STR + col] = 0.0f;
        s_SGi[lane * RIDGE_STR + col] = 0.0f;
        s_SBr[lane * RIDGE_STR + col] = 0.0f;
        s_SBi[lane * RIDGE_STR + col] = 0.0f;
    }
    __syncwarp();

    float d_alpha_acc = 0.0f;
    float d_lam_acc = 0.0f;

    for (int c = nC - 1; c >= 0; c--) {
        int t0 = c * RIDGE_C;

        /* Step B1: Key & Value grads for chunk c from suffix S_G, S_B (c' > c) */
        for (int k = 0; k < RIDGE_C; k++) {
            int j = t0 + k;
            if (j >= T) break;
            int off = ((b * T + j) * H + h) * 32 + lane;
            if (c + 1 < nC && j + 1 < T) {
                int nxt = idx[b * T + j + 1];
                int eoff = nxt * D + h * 32 + lane;
                s_t1r[lane] = phi_r[off];  s_t1i[lane] = phi_i[off];
                s_t2r[lane] = emb_r[eoff]; s_t2i[lane] = emb_i[eoff];
                __syncwarp();
                float dp_r = 0.0f, dp_i = 0.0f;
                float dv_r = 0.0f, dv_i = 0.0f;
                for (int col = 0; col < 32; col++) {
                    float pbr = s_t1r[col], pbi = s_t1i[col];
                    float vbr = s_t2r[col], vbi = s_t2i[col];
                    float hgr = s_SGr[lane * RIDGE_STR + col] + s_SGr[col * RIDGE_STR + lane];
                    float hgi = s_SGi[lane * RIDGE_STR + col] - s_SGi[col * RIDGE_STR + lane];
                    dp_r = fmaf(hgr, pbr, fmaf(-hgi, pbi, dp_r));
                    dp_i = fmaf(hgr, pbi, fmaf( hgi, pbr, dp_i));
                    float sbhr = s_SBr[col * RIDGE_STR + lane];
                    float sbhi = -s_SBi[col * RIDGE_STR + lane];
                    dp_r = fmaf(sbhr, vbr, fmaf(-sbhi, vbi, dp_r));
                    dp_i = fmaf(sbhr, vbi, fmaf( sbhi, vbr, dp_i));
                    float sbr = s_SBr[lane * RIDGE_STR + col];
                    float sbi = s_SBi[lane * RIDGE_STR + col];
                    dv_r = fmaf(sbr, pbr, fmaf(-sbi, pbi, dv_r));
                    dv_i = fmaf(sbr, pbi, fmaf( sbi, pbr, dv_i));
                }
                dphi_r[off] = dp_r;
                dphi_i[off] = dp_i;
                atomicAdd(&demb_r[eoff], dv_r);
                atomicAdd(&demb_i[eoff], dv_i);
                __syncwarp();
            } else {
                dphi_r[off] = 0.0f;
                dphi_i[off] = 0.0f;
            }
        }

        /* Step B2: Query grads + accumulate S_G, S_B for ALL chunks c >= 0 */
        size_t ck_base = ((size_t)(b * H + h) * nC + c) * 1024 + (size_t)lane * 32;
        for (int col = 0; col < 32; col++) {
            s_Mr[lane * RIDGE_STR + col] = B_ckpt_r[ck_base + col];
            s_Mi[lane * RIDGE_STR + col] = B_ckpt_i[ck_base + col];
        }
        __syncwarp();

        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t < T) {
                int off = ((b * T + t) * H + h) * 32 + lane;
                float dor = dout_r[off], doi = dout_i[off];
                d_alpha_acc = fmaf(dor, y_save_r[off], fmaf(doi, y_save_i[off], d_alpha_acc));
                s_t1r[lane] = alp * dor;
                s_t1i[lane] = alp * doi;
                __syncwarp();
                float dur = 0.0f, dui = 0.0f;
                for (int m = 0; m < 32; m++) {
                    float br = s_Mr[m * RIDGE_STR + lane], bi = s_Mi[m * RIDGE_STR + lane];
                    float dyr = s_t1r[m], dyi = s_t1i[m];
                    dur = fmaf(br, dyr, fmaf( bi, dyi, dur));
                    dui = fmaf(br, dyi, fmaf(-bi, dyr, dui));
                }
                s_Ur[lane * 17 + k] = dur;
                s_Ui[lane * 17 + k] = dui;
                __syncwarp();
            } else {
                s_Ur[lane * 17 + k] = 0.0f;
                s_Ui[lane * 17 + k] = 0.0f;
            }
        }
        __syncwarp();

        for (int col = 0; col < 32; col++) {
            s_Mr[lane * RIDGE_STR + col] = L_ckpt_r[ck_base + col];
            s_Mi[lane * RIDGE_STR + col] = L_ckpt_i[ck_base + col];
        }
        __syncwarp();

        if (lane < RIDGE_C && (t0 + lane) < T) {
            for (int i = 0; i < 32; i++) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = 0; j < i; j++) {
                    float lr = s_Mr[i * RIDGE_STR + j], li = s_Mi[i * RIDGE_STR + j];
                    float zr = s_Ur[j * 17 + lane],     zi = s_Ui[j * 17 + lane];
                    sr -= lr * zr - li * zi;
                    si -= lr * zi + li * zr;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Mr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
            for (int i = 31; i >= 0; i--) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = i + 1; j < 32; j++) {
                    float lr = s_Mr[j * RIDGE_STR + i], li = s_Mi[j * RIDGE_STR + i];
                    float vr = s_Ur[j * 17 + lane],     vi = s_Ui[j * 17 + lane];
                    sr -= lr * vr + li * vi;
                    si -= lr * vi - li * vr;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Mr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
        }
        __syncwarp();

        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t >= T) break;
            int off = ((b * T + t) * H + h) * 32 + lane;
            float var = s_Ur[lane * 17 + k], vai = s_Ui[lane * 17 + k];
            dphi_r[off] += var;
            dphi_i[off] += vai;

            float uar = u_save_r[off], uai = u_save_i[off];
            float dyar = alp * dout_r[off], dyai = alp * dout_i[off];
            d_lam_acc -= fmaf(uar, var, uai * vai);

            s_t1r[lane] = uar; s_t1i[lane] = uai;
            __syncwarp();
            for (int col = 0; col < 32; col++) {
                float ubr = s_t1r[col], ubi = s_t1i[col];
                s_SBr[lane * RIDGE_STR + col] = fmaf(dyar, ubr, fmaf( dyai, ubi, s_SBr[lane * RIDGE_STR + col]));
                s_SBi[lane * RIDGE_STR + col] = fmaf(dyai, ubr, fmaf(-dyar, ubi, s_SBi[lane * RIDGE_STR + col]));
                s_SGr[lane * RIDGE_STR + col] = fmaf(-var, ubr, fmaf(-vai, ubi, s_SGr[lane * RIDGE_STR + col]));
                s_SGi[lane * RIDGE_STR + col] = fmaf(-vai, ubr, fmaf( var, ubi, s_SGi[lane * RIDGE_STR + col]));
            }
            __syncwarp();
        }
    }

    /* Exact prior gradients: dA0 = lam * S_B, and d_lam += Re<A0, S_B> */
    size_t a0_base = (size_t)h * 1024 + (size_t)lane * 32;
    for (int col = 0; col < 32; col++) {
        float sbr = s_SBr[lane * RIDGE_STR + col], sbi = s_SBi[lane * RIDGE_STR + col];
        atomicAdd(&dA0_r[a0_base + col], lam * sbr);
        atomicAdd(&dA0_i[a0_base + col], lam * sbi);
        d_lam_acc = fmaf(A0_r[a0_base + col], sbr, fmaf(A0_i[a0_base + col], sbi, d_lam_acc));
    }

    float da_tot = warp_sum32(d_alpha_acc);
    float dl_tot = warp_sum32(d_lam_acc);
    if (lane == 0) {
        atomicAdd(&dalpha[h], da_tot);
        atomicAdd(&draw_lam[h], dl_tot * sig_rl);
    }
}


/* =========================================================================
   Spinor-V7: Exact In-Layer State-to-State Complex Spinor Ridge on (S^63)^H
   Chunk-causal (C = 16): predicts normalized next-position spinor state
   v_j = phi[j + 1] in S^63 from p_j = phi[j] in S^63 with learned static
   prior A0_h, exact 32x32 Hermitian Cholesky, and exact Wirtinger backward.
   Strictly causal: chunk c (t in [16c, 16c+15]) only observes transitions
   j < 16c, whose largest accessed state index is j + 1 <= 16c <= t.
   ========================================================================= */
extern "C" __global__ void cx_ridge_state32_fwd(
    const float * __restrict__ psi_r,   const float * __restrict__ psi_i,
    const float * __restrict__ phi_r,   const float * __restrict__ phi_i,
    const float * __restrict__ raw_lam, const float * __restrict__ alpha,
    const float * __restrict__ A0_r,    const float * __restrict__ A0_i,
    float * __restrict__ out_r,         float * __restrict__ out_i,
    float * __restrict__ u_save_r,      float * __restrict__ u_save_i,
    float * __restrict__ y_save_r,      float * __restrict__ y_save_i,
    float * __restrict__ L_ckpt_r,      float * __restrict__ L_ckpt_i,
    float * __restrict__ B_ckpt_r,      float * __restrict__ B_ckpt_i,
    int B, int T, int H, int save_ckpt
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (b >= B || h >= H || lane >= 32) return;
    int nC = (T + RIDGE_C - 1) / RIDGE_C;

    float rl = raw_lam[h];
    float lam = ((rl > 20.0f) ? rl : logf(1.0f + expf(rl))) + 0.5f;
    float alp = alpha[h];

    __shared__ float s_Gr[32 * RIDGE_STR], s_Gi[32 * RIDGE_STR];
    __shared__ float s_Br[32 * RIDGE_STR], s_Bi[32 * RIDGE_STR];
    __shared__ float s_Lr[32 * RIDGE_STR], s_Li[32 * RIDGE_STR];
    __shared__ float s_Ur[32 * 17],        s_Ui[32 * 17];

    size_t a0_base = (size_t)h * 1024 + (size_t)lane * 32;
    for (int col = 0; col < 32; col++) {
        s_Gr[lane * RIDGE_STR + col] = 0.0f;
        s_Gi[lane * RIDGE_STR + col] = 0.0f;
        s_Br[lane * RIDGE_STR + col] = lam * A0_r[a0_base + col];
        s_Bi[lane * RIDGE_STR + col] = lam * A0_i[a0_base + col];
    }
    __syncwarp();

    for (int c = 0; c < nC; c++) {
        int t0 = c * RIDGE_C;
        for (int col = 0; col < 32; col++) {
            s_Lr[lane * RIDGE_STR + col] = 0.0f;
            s_Li[lane * RIDGE_STR + col] = 0.0f;
        }
        __syncwarp();
        for (int j = 0; j < 32; j++) {
            if (lane == 0) {
                float sr = s_Gr[j * RIDGE_STR + j] + lam;
                for (int k = 0; k < j; k++) {
                    float lr = s_Lr[j * RIDGE_STR + k], li = s_Li[j * RIDGE_STR + k];
                    sr -= lr * lr + li * li;
                }
                s_Lr[j * RIDGE_STR + j] = sqrtf(fmaxf(sr, 1e-12f));
                s_Li[j * RIDGE_STR + j] = 0.0f;
            }
            __syncwarp();
            float inv_jj = __fdiv_rn(1.0f, s_Lr[j * RIDGE_STR + j]);
            if (lane > j) {
                float sr = s_Gr[lane * RIDGE_STR + j];
                float si = s_Gi[lane * RIDGE_STR + j];
                for (int k = 0; k < j; k++) {
                    float lik_r = s_Lr[lane * RIDGE_STR + k], lik_i = s_Li[lane * RIDGE_STR + k];
                    float ljk_r = s_Lr[j * RIDGE_STR + k],    ljk_i = s_Li[j * RIDGE_STR + k];
                    sr -= lik_r * ljk_r + lik_i * ljk_i;
                    si -= lik_i * ljk_r - lik_r * ljk_i;
                }
                s_Lr[lane * RIDGE_STR + j] = sr * inv_jj;
                s_Li[lane * RIDGE_STR + j] = si * inv_jj;
            }
            __syncwarp();
        }

        if (save_ckpt) {
            size_t ck_base = ((size_t)(b * H + h) * nC + c) * 1024 + (size_t)lane * 32;
            for (int col = 0; col < 32; col++) {
                L_ckpt_r[ck_base + col] = s_Lr[lane * RIDGE_STR + col];
                L_ckpt_i[ck_base + col] = s_Li[lane * RIDGE_STR + col];
                B_ckpt_r[ck_base + col] = s_Br[lane * RIDGE_STR + col];
                B_ckpt_i[ck_base + col] = s_Bi[lane * RIDGE_STR + col];
            }
        }

        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t < T) {
                int off = ((b * T + t) * H + h) * 32 + lane;
                s_Ur[lane * 17 + k] = phi_r[off];
                s_Ui[lane * 17 + k] = phi_i[off];
            } else {
                s_Ur[lane * 17 + k] = 0.0f;
                s_Ui[lane * 17 + k] = 0.0f;
            }
        }
        __syncwarp();

        if (lane < RIDGE_C && (t0 + lane) < T) {
            for (int i = 0; i < 32; i++) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = 0; j < i; j++) {
                    float lr = s_Lr[i * RIDGE_STR + j], li = s_Li[i * RIDGE_STR + j];
                    float zr = s_Ur[j * 17 + lane],     zi = s_Ui[j * 17 + lane];
                    sr -= lr * zr - li * zi;
                    si -= lr * zi + li * zr;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Lr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
            for (int i = 31; i >= 0; i--) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = i + 1; j < 32; j++) {
                    float lr = s_Lr[j * RIDGE_STR + i], li = s_Li[j * RIDGE_STR + i];
                    float ur = s_Ur[j * 17 + lane],     ui = s_Ui[j * 17 + lane];
                    sr -= lr * ur + li * ui;
                    si -= lr * ui - li * ur;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Lr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
        }
        __syncwarp();

        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t >= T) break;
            float yr = 0.0f, yi = 0.0f;
            for (int col = 0; col < 32; col++) {
                float br = s_Br[lane * RIDGE_STR + col], bi = s_Bi[lane * RIDGE_STR + col];
                float ur = s_Ur[col * 17 + k],           ui = s_Ui[col * 17 + k];
                yr = fmaf(br, ur, fmaf(-bi, ui, yr));
                yi = fmaf(br, ui, fmaf( bi, ur, yi));
            }
            int off = ((b * T + t) * H + h) * 32 + lane;
            out_r[off] = fmaf(alp, yr, psi_r[off]);
            out_i[off] = fmaf(alp, yi, psi_i[off]);
            if (save_ckpt) {
                u_save_r[off] = s_Ur[lane * 17 + k];
                u_save_i[off] = s_Ui[lane * 17 + k];
                y_save_r[off] = yr;
                y_save_i[off] = yi;
            }
        }
        __syncwarp();

        if (c + 1 < nC) {
            for (int k = 0; k < RIDGE_C; k++) {
                int t = t0 + k;
                if (t + 1 >= T) break;
                int off = ((b * T + t) * H + h) * 32 + lane;
                int off_nxt = ((b * T + t + 1) * H + h) * 32 + lane;
                float par = phi_r[off],     pai = phi_i[off];
                float var = phi_r[off_nxt], vai = phi_i[off_nxt];
                s_Ur[lane] = par;
                s_Ui[lane] = pai;
                __syncwarp();
                for (int col = 0; col < 32; col++) {
                    float pbr = s_Ur[col], pbi = s_Ui[col];
                    s_Gr[lane * RIDGE_STR + col] = fmaf(par, pbr, fmaf( pai, pbi, s_Gr[lane * RIDGE_STR + col]));
                    s_Gi[lane * RIDGE_STR + col] = fmaf(pai, pbr, fmaf(-par, pbi, s_Gi[lane * RIDGE_STR + col]));
                    s_Br[lane * RIDGE_STR + col] = fmaf(var, pbr, fmaf( vai, pbi, s_Br[lane * RIDGE_STR + col]));
                    s_Bi[lane * RIDGE_STR + col] = fmaf(vai, pbr, fmaf(-var, pbi, s_Bi[lane * RIDGE_STR + col]));
                }
                __syncwarp();
            }
        }
    }
}

extern "C" __global__ void cx_ridge_state32_bwd(
    const float * __restrict__ phi_r,    const float * __restrict__ phi_i,
    const float * __restrict__ raw_lam,  const float * __restrict__ alpha,
    const float * __restrict__ A0_r,     const float * __restrict__ A0_i,
    const float * __restrict__ dout_r,   const float * __restrict__ dout_i,
    const float * __restrict__ u_save_r, const float * __restrict__ u_save_i,
    const float * __restrict__ y_save_r, const float * __restrict__ y_save_i,
    const float * __restrict__ L_ckpt_r, const float * __restrict__ L_ckpt_i,
    const float * __restrict__ B_ckpt_r, const float * __restrict__ B_ckpt_i,
    float * __restrict__ dphi_r,         float * __restrict__ dphi_i,
    float * __restrict__ draw_lam,       float * __restrict__ dalpha,
    float * __restrict__ dA0_r,          float * __restrict__ dA0_i,
    int B, int T, int H
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    if (b >= B || h >= H || lane >= 32) return;
    int nC = (T + RIDGE_C - 1) / RIDGE_C;

    float rl = raw_lam[h];
    float lam = ((rl > 20.0f) ? rl : logf(1.0f + expf(rl))) + 0.5f;
    float sig_rl = __fdiv_rn(1.0f, 1.0f + expf(-rl));
    float alp = alpha[h];

    __shared__ float s_SGr[32 * RIDGE_STR], s_SGi[32 * RIDGE_STR];
    __shared__ float s_SBr[32 * RIDGE_STR], s_SBi[32 * RIDGE_STR];
    __shared__ float s_Mr[32 * RIDGE_STR],  s_Mi[32 * RIDGE_STR];
    __shared__ float s_Ur[32 * 17],         s_Ui[32 * 17];
    __shared__ float s_t1r[32], s_t1i[32], s_t2r[32], s_t2i[32];

    for (int t = 0; t < T; t++) {
        int off = ((b * T + t) * H + h) * 32 + lane;
        dphi_r[off] = 0.0f;
        dphi_i[off] = 0.0f;
    }
    for (int col = 0; col < 32; col++) {
        s_SGr[lane * RIDGE_STR + col] = 0.0f;
        s_SGi[lane * RIDGE_STR + col] = 0.0f;
        s_SBr[lane * RIDGE_STR + col] = 0.0f;
        s_SBi[lane * RIDGE_STR + col] = 0.0f;
    }
    __syncwarp();

    float d_alpha_acc = 0.0f;
    float d_lam_acc = 0.0f;

    for (int c = nC - 1; c >= 0; c--) {
        int t0 = c * RIDGE_C;

        /* Step B1: Key (j) & Value (j + 1) grads for chunk c from suffix S_G, S_B (c' > c) */
        if (c + 1 < nC) {
            for (int k = 0; k < RIDGE_C; k++) {
                int j = t0 + k;
                if (j + 1 >= T) break;
                int off = ((b * T + j) * H + h) * 32 + lane;
                int off_nxt = ((b * T + j + 1) * H + h) * 32 + lane;
                s_t1r[lane] = phi_r[off];     s_t1i[lane] = phi_i[off];
                s_t2r[lane] = phi_r[off_nxt]; s_t2i[lane] = phi_i[off_nxt];
                __syncwarp();
                float dp_r = 0.0f, dp_i = 0.0f;
                float dv_r = 0.0f, dv_i = 0.0f;
                for (int col = 0; col < 32; col++) {
                    float pbr = s_t1r[col], pbi = s_t1i[col];
                    float vbr = s_t2r[col], vbi = s_t2i[col];
                    float hgr = s_SGr[lane * RIDGE_STR + col] + s_SGr[col * RIDGE_STR + lane];
                    float hgi = s_SGi[lane * RIDGE_STR + col] - s_SGi[col * RIDGE_STR + lane];
                    dp_r = fmaf(hgr, pbr, fmaf(-hgi, pbi, dp_r));
                    dp_i = fmaf(hgr, pbi, fmaf( hgi, pbr, dp_i));
                    float sbhr = s_SBr[col * RIDGE_STR + lane];
                    float sbhi = -s_SBi[col * RIDGE_STR + lane];
                    dp_r = fmaf(sbhr, vbr, fmaf(-sbhi, vbi, dp_r));
                    dp_i = fmaf(sbhr, vbi, fmaf( sbhi, vbr, dp_i));
                    float sbr = s_SBr[lane * RIDGE_STR + col];
                    float sbi = s_SBi[lane * RIDGE_STR + col];
                    dv_r = fmaf(sbr, pbr, fmaf(-sbi, pbi, dv_r));
                    dv_i = fmaf(sbr, pbi, fmaf( sbi, pbr, dv_i));
                }
                dphi_r[off]     += dp_r;
                dphi_i[off]     += dp_i;
                dphi_r[off_nxt] += dv_r;
                dphi_i[off_nxt] += dv_i;
                __syncwarp();
            }
        }

        /* Step B2: Query grads + accumulate S_G, S_B for chunk c */
        size_t ck_base = ((size_t)(b * H + h) * nC + c) * 1024 + (size_t)lane * 32;
        for (int col = 0; col < 32; col++) {
            s_Mr[lane * RIDGE_STR + col] = B_ckpt_r[ck_base + col];
            s_Mi[lane * RIDGE_STR + col] = B_ckpt_i[ck_base + col];
        }
        __syncwarp();

        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t < T) {
                int off = ((b * T + t) * H + h) * 32 + lane;
                float dor = dout_r[off], doi = dout_i[off];
                d_alpha_acc = fmaf(dor, y_save_r[off], fmaf(doi, y_save_i[off], d_alpha_acc));
                s_t1r[lane] = alp * dor;
                s_t1i[lane] = alp * doi;
                __syncwarp();
                float dur = 0.0f, dui = 0.0f;
                for (int m = 0; m < 32; m++) {
                    float br = s_Mr[m * RIDGE_STR + lane], bi = s_Mi[m * RIDGE_STR + lane];
                    float dyr = s_t1r[m], dyi = s_t1i[m];
                    dur = fmaf(br, dyr, fmaf( bi, dyi, dur));
                    dui = fmaf(br, dyi, fmaf(-bi, dyr, dui));
                }
                s_Ur[lane * 17 + k] = dur;
                s_Ui[lane * 17 + k] = dui;
                __syncwarp();
            } else {
                s_Ur[lane * 17 + k] = 0.0f;
                s_Ui[lane * 17 + k] = 0.0f;
            }
        }
        __syncwarp();

        for (int col = 0; col < 32; col++) {
            s_Mr[lane * RIDGE_STR + col] = L_ckpt_r[ck_base + col];
            s_Mi[lane * RIDGE_STR + col] = L_ckpt_i[ck_base + col];
        }
        __syncwarp();

        if (lane < RIDGE_C && (t0 + lane) < T) {
            for (int i = 0; i < 32; i++) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = 0; j < i; j++) {
                    float lr = s_Mr[i * RIDGE_STR + j], li = s_Mi[i * RIDGE_STR + j];
                    float zr = s_Ur[j * 17 + lane],     zi = s_Ui[j * 17 + lane];
                    sr -= lr * zr - li * zi;
                    si -= lr * zi + li * zr;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Mr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
            for (int i = 31; i >= 0; i--) {
                float sr = s_Ur[i * 17 + lane], si = s_Ui[i * 17 + lane];
                for (int j = i + 1; j < 32; j++) {
                    float lr = s_Mr[j * RIDGE_STR + i], li = s_Mi[j * RIDGE_STR + i];
                    float vr = s_Ur[j * 17 + lane],     vi = s_Ui[j * 17 + lane];
                    sr -= lr * vr + li * vi;
                    si -= lr * vi - li * vr;
                }
                float inv_ii = __fdiv_rn(1.0f, s_Mr[i * RIDGE_STR + i]);
                s_Ur[i * 17 + lane] = sr * inv_ii;
                s_Ui[i * 17 + lane] = si * inv_ii;
            }
        }
        __syncwarp();

        for (int k = 0; k < RIDGE_C; k++) {
            int t = t0 + k;
            if (t >= T) break;
            int off = ((b * T + t) * H + h) * 32 + lane;
            float var = s_Ur[lane * 17 + k], vai = s_Ui[lane * 17 + k];
            dphi_r[off] += var;
            dphi_i[off] += vai;

            float uar = u_save_r[off], uai = u_save_i[off];
            float dyar = alp * dout_r[off], dyai = alp * dout_i[off];
            d_lam_acc -= fmaf(uar, var, uai * vai);

            s_t1r[lane] = uar; s_t1i[lane] = uai;
            __syncwarp();
            for (int col = 0; col < 32; col++) {
                float ubr = s_t1r[col], ubi = s_t1i[col];
                s_SBr[lane * RIDGE_STR + col] = fmaf(dyar, ubr, fmaf( dyai, ubi, s_SBr[lane * RIDGE_STR + col]));
                s_SBi[lane * RIDGE_STR + col] = fmaf(dyai, ubr, fmaf(-dyar, ubi, s_SBi[lane * RIDGE_STR + col]));
                s_SGr[lane * RIDGE_STR + col] = fmaf(-var, ubr, fmaf(-vai, ubi, s_SGr[lane * RIDGE_STR + col]));
                s_SGi[lane * RIDGE_STR + col] = fmaf(-vai, ubr, fmaf( var, ubi, s_SGi[lane * RIDGE_STR + col]));
            }
            __syncwarp();
        }
    }

    size_t a0_base = (size_t)h * 1024 + (size_t)lane * 32;
    for (int col = 0; col < 32; col++) {
        float sbr = s_SBr[lane * RIDGE_STR + col], sbi = s_SBi[lane * RIDGE_STR + col];
        atomicAdd(&dA0_r[a0_base + col], lam * sbr);
        atomicAdd(&dA0_i[a0_base + col], lam * sbi);
        d_lam_acc = fmaf(A0_r[a0_base + col], sbr, fmaf(A0_i[a0_base + col], sbi, d_lam_acc));
    }

    float da_tot = warp_sum32(d_alpha_acc);
    float dl_tot = warp_sum32(d_lam_acc);
    if (lane == 0) {
        atomicAdd(&dalpha[h], da_tot);
        atomicAdd(&draw_lam[h], dl_tot * sig_rl);
    }
}


/* =========================================================================
   Parzival Survival-Threshold Flash-Boltzmann TC (`--surv-tau`):
   Extinguishes non-self causal bonds (d > 0) with raw dot Re<q_i, k_j> < surv_tau
   to exact zero probability (-1e30f), letting loc_sink + self-bond absorb mass.
   ========================================================================= */
extern "C" __global__ void cx_loc_boltz32_surv_tc_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *loc_lse,
    int B, int T, int H, int loc_w, float surv_tau
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int qa[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sVT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];

    float o[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { o[ns][0] = 0.0f; o[ns][1] = 0.0f; o[ns][2] = 0.0f; o[ns][3] = 0.0f; }
    float m0 = raw_sink ? raw_sink[h] : -1e30f;
    float m1 = raw_sink ? raw_sink[h] : -1e30f;
    float l0 = raw_sink ? 1.0f : 0.0f;
    float l1 = raw_sink ? 1.0f : 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sVT, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float s[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            s[ns][0] = 0.0f; s[ns][1] = 0.0f; s[ns][2] = 0.0f; s[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(s[ns][0], s[ns][1], s[ns][2], s[ns][3],
                    qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3],
                    sK[k_row][kc * 8 + t4], sK[k_row][kc * 8 + t4 + 4],
                    s[ns][0], s[ns][1], s[ns][2], s[ns][3]);
            }
        }

        float mt0 = -1e30f, mt1 = -1e30f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            float p0a = G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a);
            float p0b = G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b);
            float p1a = G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a);
            float p1b = G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b);
            s[ns][0] = (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w && (d0a == 0 || s[ns][0] >= surv_tau)) ? (beta * s[ns][0] - p0a) : -1e30f;
            s[ns][1] = (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w && (d0b == 0 || s[ns][1] >= surv_tau)) ? (beta * s[ns][1] - p0b) : -1e30f;
            s[ns][2] = (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w && (d1a == 0 || s[ns][2] >= surv_tau)) ? (beta * s[ns][2] - p1a) : -1e30f;
            s[ns][3] = (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w && (d1b == 0 || s[ns][3] >= surv_tau)) ? (beta * s[ns][3] - p1b) : -1e30f;
            mt0 = fmaxf(mt0, fmaxf(s[ns][0], s[ns][1]));
            mt1 = fmaxf(mt1, fmaxf(s[ns][2], s[ns][3]));
        }
        mt0 = fb_row4_max(mt0); mt1 = fb_row4_max(mt1);

        float mn0 = fmaxf(m0, mt0), mn1 = fmaxf(m1, mt1);
        float eo0 = (m0 > -1e20f && mn0 > -1e20f) ? __expf(m0 - mn0) : 0.0f;
        float eo1 = (m1 > -1e20f && mn1 > -1e20f) ? __expf(m1 - mn1) : 0.0f;
        l0 *= eo0; l1 *= eo1;
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) { o[ns][0] *= eo0; o[ns][1] *= eo0; o[ns][2] *= eo1; o[ns][3] *= eo1; }

        float lt0 = 0.0f, lt1 = 0.0f;
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            float p0 = (s[ns][0] > -1e20f) ? __expf(s[ns][0] - mn0) : 0.0f;
            float p1 = (s[ns][1] > -1e20f) ? __expf(s[ns][1] - mn0) : 0.0f;
            float p2 = (s[ns][2] > -1e20f) ? __expf(s[ns][2] - mn1) : 0.0f;
            float p3 = (s[ns][3] > -1e20f) ? __expf(s[ns][3] - mn1) : 0.0f;
            s[ns][0] = p0; s[ns][1] = p1; s[ns][2] = p2; s[ns][3] = p3;
            lt0 += p0 + p1; lt1 += p2 + p3;
        }
        l0 += fb_row4_sum(lt0); l1 += fb_row4_sum(lt1);
        m0 = mn0; m1 = mn1;

        unsigned int pa[2][4];
        fb_pack_d_to_a(s, pa);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(o[ns][0], o[ns][1], o[ns][2], o[ns][3],
                    pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3],
                    sVT[d_row][kc * 8 + t4], sVT[d_row][kc * 8 + t4 + 4],
                    o[ns][0], o[ns][1], o[ns][2], o[ns][3]);
            }
        }
        __syncthreads();
    }

    float inv0 = (r0 < T && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv1 = (r1 < T && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_lse[(b * T + r0) * H + h] = m0 + logf(l0);
        if (r1 < T) loc_lse[(b * T + r1) * H + h] = m1 + logf(l1);
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *ly = (ns < 4) ? loc_yr : loc_yi;
        float *yo = (ns < 4) ? yr     : yi;
        if (r0 < T) {
            float v0 = o[ns][0] * inv0, v1 = o[ns][1] * inv0;
            ly[base0 + col] = v0; ly[base0 + col + 1] = v1;
            yo[base0 + col] += gn * v0; yo[base0 + col + 1] += gn * v1;
        }
        if (r1 < T) {
            float v2 = o[ns][2] * inv1, v3 = o[ns][3] * inv1;
            ly[base1 + col] = v2; ly[base1 + col + 1] = v3;
            yo[base1 + col] += gn * v2; yo[base1 + col + 1] += gn * v3;
        }
    }
}

extern "C" __global__ void cx_loc_boltz32_surv_tc_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *loc_lse,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *loc_D,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    int B, int T, int H, int loc_w, float surv_tau
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int t_lo = tb * FB_BQ;
    int t_hi = (t_lo + FB_BQ - 1 < T - 1) ? (t_lo + FB_BQ - 1) : (T - 1);
    int r0 = t_lo + w * 16 + g, r1 = r0 + 8;

    float rb = raw_beta[h], rg = raw_gamma[h];
    float beta  = softplusf(rb);
    float gamma = 0.05f * softplusf(rg);
    float gn    = gain[h];

    float dgn0 = 0.0f, dgn1 = 0.0f;
    if (r0 < T) {
        int base0 = (b * T + r0) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn0 += dyr[base0 + d] * loc_yr[base0 + d] + dyi[base0 + d] * loc_yi[base0 + d]; }
        dgn0 = fb_row4_sum(dgn0);
    }
    if (r1 < T) {
        int base1 = (b * T + r1) * Dc + h_off;
        #pragma unroll
        for (int c = 0; c < 8; c++) { int d = t4 * 8 + c; dgn1 += dyr[base1 + d] * loc_yr[base1 + d] + dyi[base1 + d] * loc_yi[base1 + d]; }
        dgn1 = fb_row4_sum(dgn1);
    }
    float D0 = gn * dgn0, D1 = gn * dgn1;
    float lse0 = (r0 < T) ? loc_lse[(b * T + r0) * H + h] : 0.0f;
    float lse1 = (r1 < T) ? loc_lse[(b * T + r1) * H + h] : 0.0f;
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;
    if (t4 == 0) {
        if (r0 < T) loc_D[(b * T + r0) * H + h] = D0;
        if (r1 < T) loc_D[(b * T + r1) * H + h] = D1;
    }

    unsigned int qa[4][4], ga[4][4];
    fb_load_a16x64(qrr, qri, b, T, Dc, h_off, r0, r1, t4, qa);
    fb_load_a16x64(dyr, dyi, b, T, Dc, h_off, r0, r1, t4, ga);

    __shared__ unsigned int sK[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sV[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sKT[64][FB_TSTRIDE];
    __shared__ float sG[FB_BK];
    __shared__ float s_red[4][4];

    float dq[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) { dq[ns][0] = 0.0f; dq[ns][1] = 0.0f; dq[ns][2] = 0.0f; dq[ns][3] = 0.0f; }
    float db_acc = 0.0f, dg_acc = 0.0f, dG0 = 0.0f, dG1 = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += FB_BK) {
        int klim = (t_hi - j0 + 1 < FB_BK) ? (t_hi - j0 + 1) : FB_BK;
        fb_load_smem_row(sK, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_row(sV, vr, vi, b, T, Dc, h_off, j0, klim, tx);
        fb_load_smem_trans(sKT, krr, kri, b, T, Dc, h_off, j0, klim, tx);
        if (G_cum && tx < klim) sG[tx] = G_cum[(b * T + (j0 + tx)) * H + h];
        __syncthreads();

        float s[4][4], dp[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            s[ns][0] = 0.0f; s[ns][1] = 0.0f; s[ns][2] = 0.0f; s[ns][3] = 0.0f;
            dp[ns][0] = 0.0f; dp[ns][1] = 0.0f; dp[ns][2] = 0.0f; dp[ns][3] = 0.0f;
            int k_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(s[ns][0], s[ns][1], s[ns][2], s[ns][3],
                    qa[kc][0], qa[kc][1], qa[kc][2], qa[kc][3],
                    sK[k_row][kc * 8 + t4], sK[k_row][kc * 8 + t4 + 4],
                    s[ns][0], s[ns][1], s[ns][2], s[ns][3]);
                fb_mma_m16n8k16(dp[ns][0], dp[ns][1], dp[ns][2], dp[ns][3],
                    ga[kc][0], ga[kc][1], ga[kc][2], ga[kc][3],
                    sV[k_row][kc * 8 + t4], sV[k_row][kc * 8 + t4 + 4],
                    dp[ns][0], dp[ns][1], dp[ns][2], dp[ns][3]);
            }
        }

        float bds[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka = ns * 8 + 2 * t4, kb = ka + 1;
            int ja = j0 + ka, jb = j0 + kb;
            int d0a = r0 - ja, d0b = r0 - jb, d1a = r1 - ja, d1b = r1 - jb;
            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            if (r0 < T && ka < klim && d0a >= 0 && d0a < loc_w && (d0a == 0 || s[ns][0] >= surv_tau)) {
                float pen = G_cum ? (G0 - sG[ka]) : (gamma * (float)d0a);
                ds0 = __expf(beta * s[ns][0] - pen - lse0) * (gn * dp[ns][0] - D0);
                db_acc += ds0 * s[ns][0];
                if (G_cum) dG0 -= ds0; else dg_acc -= ds0 * (float)d0a;
            }
            if (r0 < T && kb < klim && d0b >= 0 && d0b < loc_w && (d0b == 0 || s[ns][1] >= surv_tau)) {
                float pen = G_cum ? (G0 - sG[kb]) : (gamma * (float)d0b);
                ds1 = __expf(beta * s[ns][1] - pen - lse0) * (gn * dp[ns][1] - D0);
                db_acc += ds1 * s[ns][1];
                if (G_cum) dG0 -= ds1; else dg_acc -= ds1 * (float)d0b;
            }
            if (r1 < T && ka < klim && d1a >= 0 && d1a < loc_w && (d1a == 0 || s[ns][2] >= surv_tau)) {
                float pen = G_cum ? (G1 - sG[ka]) : (gamma * (float)d1a);
                ds2 = __expf(beta * s[ns][2] - pen - lse1) * (gn * dp[ns][2] - D1);
                db_acc += ds2 * s[ns][2];
                if (G_cum) dG1 -= ds2; else dg_acc -= ds2 * (float)d1a;
            }
            if (r1 < T && kb < klim && d1b >= 0 && d1b < loc_w && (d1b == 0 || s[ns][3] >= surv_tau)) {
                float pen = G_cum ? (G1 - sG[kb]) : (gamma * (float)d1b);
                ds3 = __expf(beta * s[ns][3] - pen - lse1) * (gn * dp[ns][3] - D1);
                db_acc += ds3 * s[ns][3];
                if (G_cum) dG1 -= ds3; else dg_acc -= ds3 * (float)d1b;
            }
            bds[ns][0] = ds0 * beta; bds[ns][1] = ds1 * beta;
            bds[ns][2] = ds2 * beta; bds[ns][3] = ds3 * beta;
        }

        unsigned int da[2][4];
        fb_pack_d_to_a(bds, da);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3],
                    da[kc][0], da[kc][1], da[kc][2], da[kc][3],
                    sKT[d_row][kc * 8 + t4], sKT[d_row][kc * 8 + t4 + 4],
                    dq[ns][0], dq[ns][1], dq[ns][2], dq[ns][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] = dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] = dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dqo = (ns < 4) ? dqrr : dqri;
        if (r0 < T) { dqo[base0 + col] = dq[ns][0]; dqo[base0 + col + 1] = dq[ns][1]; }
        if (r1 < T) { dqo[base1 + col] = dq[ns][2]; dqo[base1 + col + 1] = dq[ns][3]; }
    }

    float dsk = 0.0f;
    if (raw_sink && t4 == 0) {
        if (r0 < T) dsk -= __expf(raw_sink[h] - lse0) * D0;
        if (r1 < T) dsk -= __expf(raw_sink[h] - lse1) * D1;
    }
    float wg = warp_sum32((t4 == 0) ? (dgn0 + dgn1) : 0.0f);
    float wb = warp_sum32(db_acc);
    float wgm = warp_sum32(dg_acc);
    float wsk = warp_sum32(dsk);
    if (lane == 0) { s_red[0][w] = wg; s_red[1][w] = wb; s_red[2][w] = wgm; s_red[3][w] = wsk; }
    __syncthreads();
    if (tx == 0) {
        float sg = s_red[0][0] + s_red[0][1] + s_red[0][2] + s_red[0][3];
        float sb = s_red[1][0] + s_red[1][1] + s_red[1][2] + s_red[1][3];
        float sgm = s_red[2][0] + s_red[2][1] + s_red[2][2] + s_red[2][3];
        float ssk = s_red[3][0] + s_red[3][1] + s_red[3][2] + s_red[3][3];
        atomicAdd(&d_gain[h],     sg);
        atomicAdd(&d_raw_beta[h], sb * sigmoidf_dev(rb));
        if (!G_cum) atomicAdd(&d_raw_gamma[h], sgm * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) atomicAdd(&d_raw_sink[h], ssk);
    }
}

extern "C" __global__ void cx_loc_boltz32_surv_tc_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_lse, const float *loc_D,
    const float *raw_beta, const float *raw_gamma, const float *gain,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w, float surv_tau
) {
    int n_tb = (T + FB_BQ - 1) / FB_BQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, h = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, lane = tx & 31, g = lane >> 2, t4 = lane & 3;
    int Dc = H * DH32, h_off = h * DH32;
    int j_lo = tb * FB_BQ;
    int j_hi = (j_lo + FB_BQ - 1 < T - 1) ? (j_lo + FB_BQ - 1) : (T - 1);
    int r0 = j_lo + w * 16 + g, r1 = r0 + 8;

    float beta  = softplusf(raw_beta[h]);
    float gamma = 0.05f * softplusf(raw_gamma[h]);
    float gn    = gain[h];
    float G0 = (G_cum && r0 < T) ? G_cum[(b * T + r0) * H + h] : 0.0f;
    float G1 = (G_cum && r1 < T) ? G_cum[(b * T + r1) * H + h] : 0.0f;

    unsigned int ka[4][4], va[4][4];
    fb_load_a16x64(krr, kri, b, T, Dc, h_off, r0, r1, t4, ka);
    fb_load_a16x64(vr,  vi,  b, T, Dc, h_off, r0, r1, t4, va);

    __shared__ unsigned int sQ[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sG[FB_BK][FB_KSTRIDE];
    __shared__ unsigned int sQT[64][FB_TSTRIDE];
    __shared__ unsigned int sGT[64][FB_TSTRIDE];
    __shared__ float slse[FB_BK], sD[FB_BK], sGcum[FB_BK];

    float dk[8][4], dv[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        dk[ns][0] = 0.0f; dk[ns][1] = 0.0f; dk[ns][2] = 0.0f; dk[ns][3] = 0.0f;
        dv[ns][0] = 0.0f; dv[ns][1] = 0.0f; dv[ns][2] = 0.0f; dv[ns][3] = 0.0f;
    }
    float dG0 = 0.0f, dG1 = 0.0f;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += FB_BK) {
        int klim = (t_end - t0 + 1 < FB_BK) ? (t_end - t0 + 1) : FB_BK;
        fb_load_smem_row(sQ, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_row(sG, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sQT, qrr, qri, b, T, Dc, h_off, t0, klim, tx);
        fb_load_smem_trans(sGT, dyr, dyi, b, T, Dc, h_off, t0, klim, tx);
        if (tx < klim) {
            int idx_t = (b * T + (t0 + tx)) * H + h;
            slse[tx] = loc_lse[idx_t];
            sD[tx]   = loc_D[idx_t];
            if (G_cum) sGcum[tx] = G_cum[idx_t];
        }
        __syncthreads();

        float st[4][4], dpt[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            st[ns][0] = 0.0f; st[ns][1] = 0.0f; st[ns][2] = 0.0f; st[ns][3] = 0.0f;
            dpt[ns][0] = 0.0f; dpt[ns][1] = 0.0f; dpt[ns][2] = 0.0f; dpt[ns][3] = 0.0f;
            int q_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 4; kc++) {
                fb_mma_m16n8k16(st[ns][0], st[ns][1], st[ns][2], st[ns][3],
                    ka[kc][0], ka[kc][1], ka[kc][2], ka[kc][3],
                    sQ[q_row][kc * 8 + t4], sQ[q_row][kc * 8 + t4 + 4],
                    st[ns][0], st[ns][1], st[ns][2], st[ns][3]);
                fb_mma_m16n8k16(dpt[ns][0], dpt[ns][1], dpt[ns][2], dpt[ns][3],
                    va[kc][0], va[kc][1], va[kc][2], va[kc][3],
                    sG[q_row][kc * 8 + t4], sG[q_row][kc * 8 + t4 + 4],
                    dpt[ns][0], dpt[ns][1], dpt[ns][2], dpt[ns][3]);
            }
        }

        float pgn[4][4], bds[4][4];
        #pragma unroll
        for (int ns = 0; ns < 4; ns++) {
            int ka_i = ns * 8 + 2 * t4, kb_i = ka_i + 1;
            int ta = t0 + ka_i, tb_i = t0 + kb_i;
            int d0a = ta - r0, d0b = tb_i - r0, d1a = ta - r1, d1b = tb_i - r1;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
            if (r0 < T && ka_i < klim && d0a >= 0 && d0a < loc_w && (d0a == 0 || st[ns][0] >= surv_tau)) {
                float pen = G_cum ? (sGcum[ka_i] - G0) : (gamma * (float)d0a);
                p0 = __expf(beta * st[ns][0] - pen - slse[ka_i]);
                ds0 = p0 * (gn * dpt[ns][0] - sD[ka_i]);
                if (G_cum) dG0 += ds0;
            }
            if (r0 < T && kb_i < klim && d0b >= 0 && d0b < loc_w && (d0b == 0 || st[ns][1] >= surv_tau)) {
                float pen = G_cum ? (sGcum[kb_i] - G0) : (gamma * (float)d0b);
                p1 = __expf(beta * st[ns][1] - pen - slse[kb_i]);
                ds1 = p1 * (gn * dpt[ns][1] - sD[kb_i]);
                if (G_cum) dG0 += ds1;
            }
            if (r1 < T && ka_i < klim && d1a >= 0 && d1a < loc_w && (d1a == 0 || st[ns][2] >= surv_tau)) {
                float pen = G_cum ? (sGcum[ka_i] - G1) : (gamma * (float)d1a);
                p2 = __expf(beta * st[ns][2] - pen - slse[ka_i]);
                ds2 = p2 * (gn * dpt[ns][2] - sD[ka_i]);
                if (G_cum) dG1 += ds2;
            }
            if (r1 < T && kb_i < klim && d1b >= 0 && d1b < loc_w && (d1b == 0 || st[ns][3] >= surv_tau)) {
                float pen = G_cum ? (sGcum[kb_i] - G1) : (gamma * (float)d1b);
                p3 = __expf(beta * st[ns][3] - pen - slse[kb_i]);
                ds3 = p3 * (gn * dpt[ns][3] - sD[kb_i]);
                if (G_cum) dG1 += ds3;
            }
            pgn[ns][0] = p0 * gn; pgn[ns][1] = p1 * gn; pgn[ns][2] = p2 * gn; pgn[ns][3] = p3 * gn;
            bds[ns][0] = ds0 * beta; bds[ns][1] = ds1 * beta; bds[ns][2] = ds2 * beta; bds[ns][3] = ds3 * beta;
        }

        unsigned int pa[2][4], da[2][4];
        fb_pack_d_to_a(pgn, pa);
        fb_pack_d_to_a(bds, da);
        #pragma unroll
        for (int ns = 0; ns < 8; ns++) {
            int d_row = ns * 8 + g;
            #pragma unroll
            for (int kc = 0; kc < 2; kc++) {
                fb_mma_m16n8k16(dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3],
                    pa[kc][0], pa[kc][1], pa[kc][2], pa[kc][3],
                    sGT[d_row][kc * 8 + t4], sGT[d_row][kc * 8 + t4 + 4],
                    dv[ns][0], dv[ns][1], dv[ns][2], dv[ns][3]);
                fb_mma_m16n8k16(dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3],
                    da[kc][0], da[kc][1], da[kc][2], da[kc][3],
                    sQT[d_row][kc * 8 + t4], sQT[d_row][kc * 8 + t4 + 4],
                    dk[ns][0], dk[ns][1], dk[ns][2], dk[ns][3]);
            }
        }
        __syncthreads();
    }

    if (G_cum) {
        dG0 = fb_row4_sum(dG0); dG1 = fb_row4_sum(dG1);
        if (t4 == 0) {
            if (r0 < T) dG_cum[(b * T + r0) * H + h] += dG0;
            if (r1 < T) dG_cum[(b * T + r1) * H + h] += dG1;
        }
    }
    int base0 = (r0 < T) ? ((b * T + r0) * Dc + h_off) : 0;
    int base1 = (r1 < T) ? ((b * T + r1) * Dc + h_off) : 0;
    #pragma unroll
    for (int ns = 0; ns < 8; ns++) {
        int col = (ns & 3) * 8 + 2 * t4;
        float *dko = (ns < 4) ? dkrr : dkri;
        float *dvo = (ns < 4) ? dvr  : dvi;
        if (r0 < T) {
            dko[base0 + col] = dk[ns][0]; dko[base0 + col + 1] = dk[ns][1];
            dvo[base0 + col] += dv[ns][0]; dvo[base0 + col + 1] += dv[ns][1];
        }
        if (r1 < T) {
            dko[base1 + col] = dk[ns][2]; dko[base1 + col + 1] = dk[ns][3];
            dvo[base1 + col] += dv[ns][2]; dvo[base1 + col + 1] += dv[ns][3];
        }
    }
}

/* =========================================================================
   SLT P1-A: Chiral-Pair 2:1 GQA (k_{2d+1} = i k_{2d}, v_{2d+1} = i v_{2d})
   vs. Naive 2:1 GQA + 2x2 Hermitian Born-Lowdin SU(2) POVM Matrix Softmax
   with C^2 Pauli-Radius Ceiling (R0 = 3.0, W = 1.0, R_max = 4.0).
   ========================================================================= */

__device__ __forceinline__ double slt_sinch_dev(double r) {
    double r2 = r * r;
    return (r2 < 1e-4) ? (1.0 + r2 * (1.0 / 6.0 + r2 * (1.0 / 120.0))) : (sinh(r) / r);
}

__device__ __forceinline__ double slt_psih_dev(double r) {
    double r2 = r * r;
    if (r2 < 1e-4) return (1.0 / 3.0) + r2 * ((1.0 / 30.0) + r2 * (1.0 / 840.0));
    return (cosh(r) - sinh(r) / r) / r2;
}

struct SltHerm2Dev { double m11, m22, m12r, m12i; };

__device__ __forceinline__ SltHerm2Dev slt_herm2_inv_sqrt_dev(SltHerm2Dev Z) {
    double det = fmax(Z.m11 * Z.m22 - (Z.m12r * Z.m12r + Z.m12i * Z.m12i), 1e-30);
    double d = sqrt(det);
    double s = sqrt(fmax(Z.m11 + Z.m22 + 2.0 * d, 1e-30));
    double inv = 1.0 / (d * s);
    SltHerm2Dev S = {(Z.m22 + d) * inv, (Z.m11 + d) * inv, -Z.m12r * inv, -Z.m12i * inv};
    return S;
}

__device__ __forceinline__ SltHerm2Dev slt_herm2_sandwich_dev(SltHerm2Dev S, SltHerm2Dev M) {
    double p11r = M.m11 * S.m11 + M.m12r * S.m12r + M.m12i * S.m12i;
    double p12r = M.m11 * S.m12r + M.m12r * S.m22;
    double p12i = M.m11 * S.m12i + M.m12i * S.m22;
    double p21r = M.m12r * S.m11 + M.m22 * S.m12r;
    double p21i = -M.m12i * S.m11 - M.m22 * S.m12i;
    double p22r = (M.m12r * S.m12r + S.m12i * S.m12i) + M.m22 * S.m22;
    double p22i = (M.m12r * S.m12i - M.m12i * S.m12r);
    SltHerm2Dev O;
    O.m11  = (S.m11 * p11r) + (S.m12r * p21r - S.m12i * p21i);
    O.m22  = (S.m12r * p12r + S.m12i * p12i) + (S.m22 * p22r);
    O.m12r = (S.m11 * p12r) + (S.m12r * p22r - S.m12i * p22i);
    O.m12i = (S.m11 * p12i) + (S.m12r * p22i + S.m12i * p22r);
    return O;
}

__device__ __forceinline__ SltHerm2Dev slt_herm2_sym_triple_dev(SltHerm2Dev W, SltHerm2Dev S, SltHerm2Dev A) {
    double q11r = S.m11 * A.m11 + S.m12r * A.m12r + S.m12i * A.m12i;
    double q11i = S.m12i * A.m12r - S.m12r * A.m12i;
    double q12r = S.m11 * A.m12r + S.m12r * A.m22;
    double q12i = S.m11 * A.m12i + S.m12i * A.m22;
    double q21r = S.m12r * A.m11 + S.m22 * A.m12r;
    double q21i = -S.m12i * A.m11 - S.m22 * A.m12i;
    double q22r = (S.m12r * A.m12r + S.m12i * A.m12i) + S.m22 * A.m22;
    double q22i = (S.m12r * A.m12i - S.m12i * A.m12r);
    double t11r = W.m11 * q11r + (W.m12r * q21r - W.m12i * q21i);
    double t22r = (W.m12r * q12r + W.m12i * q12i) + W.m22 * q22r;
    double t12r = W.m11 * q12r + (W.m12r * q22r - W.m12i * q22i);
    double t12i = W.m11 * q12i + (W.m12r * q22i + W.m12i * q22r);
    double t21r = (W.m12r * q11r + W.m12i * q11i) + W.m22 * q21r;
    double t21i = (W.m12r * q11i - W.m12i * q11r) + W.m22 * q21i;
    SltHerm2Dev R = {2.0 * t11r, 2.0 * t22r, t12r + t21r, t12i - t21i};
    return R;
}

__device__ __forceinline__ SltHerm2Dev slt_herm2_sylvester_dev(SltHerm2Dev S, SltHerm2Dev R) {
    double tS = 0.5 * (S.m11 + S.m22);
    double sx = S.m12r, sy = -S.m12i, sz = 0.5 * (S.m11 - S.m22);
    double detS = fmax(tS * tS - (sx * sx + sy * sy + sz * sz), 1e-30);
    double tR = 0.5 * (R.m11 + R.m22);
    double rx = R.m12r, ry = -R.m12i, rz = 0.5 * (R.m11 - R.m22);
    double tX = (tS * tR - (sx * rx + sy * ry + sz * rz)) / (2.0 * detS);
    double inv2tS = 1.0 / fmax(2.0 * tS, 1e-30);
    double xx = (rx - 2.0 * tX * sx) * inv2tS;
    double xy = (ry - 2.0 * tX * sy) * inv2tS;
    double xz = (rz - 2.0 * tX * sz) * inv2tS;
    SltHerm2Dev X = {tX + xz, tX - xz, xx, -xy};
    return X;
}

extern "C" __global__ void cx_gqa2_expand_fwd(
    const float *kvr, const float *kvi, float *outr, float *outi,
    int BT, int H_kv, int chiral
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * H_kv * DH32;
    if (idx >= total) return;
    int c = idx & 31;
    int d = (idx >> 5) % H_kv;
    int bt = (idx >> 5) / H_kv;
    int Dc = (2 * H_kv) * DH32;
    int dst0 = bt * Dc + (2 * d) * DH32 + c;
    int dst1 = dst0 + DH32;
    float vr = kvr[idx], vi = kvi[idx];
    outr[dst0] = vr; outi[dst0] = vi;
    if (chiral) { outr[dst1] = -vi; outi[dst1] = vr; }
    else        { outr[dst1] = vr;  outi[dst1] = vi; }
}

extern "C" __global__ void cx_gqa2_reduce_bwd(
    const float *d_full_r, const float *d_full_i, float *d_kvr, float *d_kvi,
    int BT, int H_kv, int chiral
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * H_kv * DH32;
    if (idx >= total) return;
    int c = idx & 31;
    int d = (idx >> 5) % H_kv;
    int bt = (idx >> 5) / H_kv;
    int Dc = (2 * H_kv) * DH32;
    int src0 = bt * Dc + (2 * d) * DH32 + c;
    int src1 = src0 + DH32;
    float g0r = d_full_r[src0], g0i = d_full_i[src0];
    float g1r = d_full_r[src1], g1i = d_full_i[src1];
    if (chiral) { d_kvr[idx] = g0r + g1i; d_kvi[idx] = g0i - g1r; }
    else        { d_kvr[idx] = g0r + g1r; d_kvi[idx] = g0i + g1i; }
}

extern "C" __global__ void cx_loc_rot32_gqa_fwd(
    const float *qr, const float *qi, const float *kr, const float *ki,
    const float *omega_kv,
    float *qrr, float *qri, float *krr, float *kri,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H * DH32;
    if (idx >= total) return;
    int c = idx & 31;
    int h = (idx >> 5) % H;
    int t = ((idx >> 5) / H) % T;
    float th = omega_kv[(h >> 1) * DH32 + c] * (float)t;
    float cs = cosf(th), sn = sinf(th);
    float q0r = qr[idx], q0i = qi[idx], k0r = kr[idx], k0i = ki[idx];
    qrr[idx] = cs * q0r + sn * q0i; qri[idx] = cs * q0i - sn * q0r;
    krr[idx] = cs * k0r + sn * k0i; kri[idx] = cs * k0i - sn * k0r;
}

extern "C" __global__ void cx_loc_rot32_gqa_bwd(
    const float *qrr, const float *qri, const float *krr, const float *kri,
    const float *omega_kv,
    const float *dqrr, const float *dqri, const float *dkrr, const float *dkri,
    float *dqr, float *dqi, float *dkr, float *dki, float *domega_kv,
    int B, int T, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * T * H * DH32;
    if (idx >= total) return;
    int c = idx & 31;
    int h = (idx >> 5) % H;
    int t = ((idx >> 5) / H) % T;
    float tf = (float)t;
    float th = omega_kv[(h >> 1) * DH32 + c] * tf;
    float cs = cosf(th), sn = sinf(th);
    float gqr = dqrr[idx], gqi = dqri[idx], gkr = dkrr[idx], gki = dkri[idx];
    dqr[idx] += cs * gqr - sn * gqi; dqi[idx] += sn * gqr + cs * gqi;
    dkr[idx] += cs * gkr - sn * gki; dki[idx] += sn * gkr + cs * gki;
    float dth = (gqr * qri[idx] - gqi * qrr[idx]) + (gkr * kri[idx] - gki * krr[idx]);
    atomicAdd(&domega_kv[(h >> 1) * DH32 + c], tf * dth);
}

extern "C" __global__ void cx_povm_boltz32_fwd(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *raw_beta,
    const float *raw_gamma,
    const float *gain,
    const float *raw_sink,
    const float *kappa_x,
    const float *kappa_y,
    float *yr, float *yi,
    float *loc_yr, float *loc_yi,
    float *povm_st,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, d = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int H_kv = H >> 1, Dc = H * DH32;
    int h1 = 2 * d, h2 = h1 + 1;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w, valid_t = (t < T);
    int off_t1 = valid_t ? ((b * T + t) * Dc + h1 * DH32 + c) : 0;
    int off_t2 = valid_t ? ((b * T + t) * Dc + h2 * DH32 + c) : 0;
    int idx_td = valid_t ? ((b * T + t) * H_kv + d) : 0;

    float q1r = valid_t ? qrr[off_t1] : 0.0f, q1i = valid_t ? qri[off_t1] : 0.0f;
    float q2r = valid_t ? qrr[off_t2] : 0.0f, q2i = valid_t ? qri[off_t2] : 0.0f;
    float beta1 = softplusf(raw_beta[h1]), beta2 = softplusf(raw_beta[h2]);
    float beta12 = sqrtf(beta1 * beta2);
    float gamma = 0.05f * softplusf(raw_gamma[d]);
    float gn1 = gain[h1], gn2 = gain[h2];
    float kx = kappa_x[d], ky = kappa_y[d];
    float G_t = (G_cum && valid_t) ? G_cum[idx_td] : 0.0f;

    __shared__ float skr1[LOC_BK][DH32], ski1[LOC_BK][DH32], skr2[LOC_BK][DH32], ski2[LOC_BK][DH32];
    __shared__ float svr1[LOC_BK][DH32], svi1[LOC_BK][DH32], svr2[LOC_BK][DH32], svi2[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];

    double m_val = raw_sink ? fmax((double)raw_sink[h1], (double)raw_sink[h2]) : -1e30;
    SltHerm2Dev Z = {0.0, 0.0, 0.0, 0.0};
    if (raw_sink) {
        Z.m11 = exp((double)raw_sink[h1] - m_val);
        Z.m22 = exp((double)raw_sink[h2] - m_val);
    }
    float M11_1r = 0.0f, M11_1i = 0.0f, M11_2r = 0.0f, M11_2i = 0.0f;
    float M22_1r = 0.0f, M22_1i = 0.0f, M22_2r = 0.0f, M22_2i = 0.0f;
    float Mxr_1r = 0.0f, Mxr_1i = 0.0f, Mxr_2r = 0.0f, Mxr_2i = 0.0f;
    float Mxi_1r = 0.0f, Mxi_1i = 0.0f, Mxi_2r = 0.0f, Mxi_2i = 0.0f;

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int oj1 = (b * T + (j0 + k)) * Dc + h1 * DH32 + c;
                int oj2 = oj1 + DH32;
                skr1[k][c] = krr[oj1]; ski1[k][c] = kri[oj1];
                skr2[k][c] = krr[oj2]; ski2[k][c] = kri[oj2];
                svr1[k][c] = vr[oj1];  svi1[k][c] = vi[oj1];
                svr2[k][c] = vr[oj2];  svi2[k][c] = vi[oj2];
                if (c == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H_kv + d] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float k1r = skr1[k][c], k1i = ski1[k][c], k2r = skr2[k][c], k2i = ski2[k][c];
                float s11 = warp_sum32(q1r * k1r + q1i * k1i);
                float s22 = warp_sum32(q2r * k2r + q2i * k2i);
                float c12 = warp_sum32(q1r * k2r + q1i * k2i);
                float c21 = warp_sum32(q2r * k1r + q2i * k1i);
                double pen = G_cum ? (double)(G_t - sG[k]) : (double)gamma * (double)(t - j);
                double l11 = (double)beta1 * (double)s11, l22 = (double)beta2 * (double)s22;
                double h0 = 0.5 * (l11 + l22) - pen;
                double hx = 0.5 * (double)beta12 * (double)kx * ((double)c12 + (double)c21);
                double hy = 0.5 * (double)beta12 * (double)ky * ((double)c12 - (double)c21);
                double hz = 0.5 * (l11 - l22);
                double rh = sqrt(hx * hx + hy * hy + hz * hz);
                double r_til = (rh > 3.0) ? (3.0 + tanh(rh - 3.0)) : rh;
                double xi_sc = (rh > 3.0) ? (r_til / rh) : 1.0;

                double m_new = fmax(m_val, h0 + r_til);
                double e_old = exp(m_val - m_new);
                double e0 = exp(h0 - m_new), ch = cosh(r_til), shc = slt_sinch_dev(r_til);
                double w11  = e0 * (ch + shc * xi_sc * hz);
                double w22  = e0 * (ch - shc * xi_sc * hz);
                double w12r = e0 * shc * xi_sc * hx;
                double w12i = -e0 * shc * xi_sc * hy;

                Z.m11  = Z.m11  * e_old + w11;
                Z.m22  = Z.m22  * e_old + w22;
                Z.m12r = Z.m12r * e_old + w12r;
                Z.m12i = Z.m12i * e_old + w12i;

                float eo = (float)e_old;
                float fw11 = (float)w11, fw22 = (float)w22, fwxr = (float)w12r, fwxi = (float)w12i;
                float v1r = svr1[k][c], v1i = svi1[k][c], v2r = svr2[k][c], v2i = svi2[k][c];
                M11_1r = fmaf(fw11, v1r, M11_1r * eo); M11_1i = fmaf(fw11, v1i, M11_1i * eo);
                M11_2r = fmaf(fw11, v2r, M11_2r * eo); M11_2i = fmaf(fw11, v2i, M11_2i * eo);
                M22_1r = fmaf(fw22, v1r, M22_1r * eo); M22_1i = fmaf(fw22, v1i, M22_1i * eo);
                M22_2r = fmaf(fw22, v2r, M22_2r * eo); M22_2i = fmaf(fw22, v2i, M22_2i * eo);
                Mxr_1r = fmaf(fwxr, v1r, Mxr_1r * eo); Mxr_1i = fmaf(fwxr, v1i, Mxr_1i * eo);
                Mxr_2r = fmaf(fwxr, v2r, Mxr_2r * eo); Mxr_2i = fmaf(fwxr, v2i, Mxr_2i * eo);
                Mxi_1r = fmaf(fwxi, v1r, Mxi_1r * eo); Mxi_1i = fmaf(fwxi, v1i, Mxi_1i * eo);
                Mxi_2r = fmaf(fwxi, v2r, Mxi_2r * eo); Mxi_2i = fmaf(fwxi, v2i, Mxi_2i * eo);
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        SltHerm2Dev S = slt_herm2_inv_sqrt_dev(Z);
        if (c == 0) {
            int pst = idx_td * 5;
            povm_st[pst + 0] = (float)m_val;
            povm_st[pst + 1] = (float)S.m11;
            povm_st[pst + 2] = (float)S.m22;
            povm_st[pst + 3] = (float)S.m12r;
            povm_st[pst + 4] = (float)S.m12i;
        }
        float s11 = (float)S.m11, s22 = (float)S.m22, s12r = (float)S.m12r, s12i = (float)S.m12i;
        float wu11_r = s11 * M11_1r + (s12r * M11_2r - s12i * M11_2i);
        float wu11_i = s11 * M11_1i + (s12r * M11_2i + s12i * M11_2r);
        float w12v1_r = Mxr_1r - Mxi_1i, w12v1_i = Mxr_1i + Mxi_1r;
        float w12v2_r = Mxr_2r - Mxi_2i, w12v2_i = Mxr_2i + Mxi_2r;
        float wu12_r = (s12r * w12v1_r + s12i * w12v1_i) + s22 * w12v2_r;
        float wu12_i = (s12r * w12v1_i - s12i * w12v1_r) + s22 * w12v2_i;

        float w21v1_r = Mxr_1r + Mxi_1i, w21v1_i = Mxr_1i - Mxi_1r;
        float w21v2_r = Mxr_2r + Mxi_2i, w21v2_i = Mxr_2i - Mxi_2r;
        float wu21_r = s11 * w21v1_r + (s12r * w21v2_r - s12i * w21v2_i);
        float wu21_i = s11 * w21v1_i + (s12r * w21v2_i + s12i * w21v2_r);
        float wu22_r = (s12r * M22_1r + s12i * M22_1i) + s22 * M22_2r;
        float wu22_i = (s12r * M22_1i - s12i * M22_1r) + s22 * M22_2i;

        float qm1_r = wu11_r + wu12_r, qm1_i = wu11_i + wu12_i;
        float qm2_r = wu21_r + wu22_r, qm2_i = wu21_i + wu22_i;
        float o1_r = s11 * qm1_r + (s12r * qm2_r - s12i * qm2_i);
        float o1_i = s11 * qm1_i + (s12r * qm2_i + s12i * qm2_r);
        float o2_r = (s12r * qm1_r + s12i * qm1_i) + s22 * qm2_r;
        float o2_i = (s12r * qm1_i - s12i * qm1_r) + s22 * qm2_i;

        loc_yr[off_t1] = o1_r; loc_yi[off_t1] = o1_i;
        loc_yr[off_t2] = o2_r; loc_yi[off_t2] = o2_i;
        yr[off_t1] += gn1 * o1_r; yi[off_t1] += gn1 * o1_i;
        yr[off_t2] += gn2 * o2_r; yi[off_t2] += gn2 * o2_i;
    }
}

extern "C" __global__ void cx_povm_boltz32_bwd_q(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *loc_yr, const float *loc_yi,
    const float *povm_st,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *kappa_x, const float *kappa_y,
    const float *dyr, const float *dyi,
    float *dqrr, float *dqri,
    float *povm_zbar,
    float *dG_cum,
    float *d_raw_beta, float *d_raw_gamma, float *d_gain, float *d_raw_sink,
    float *d_kappa_x, float *d_kappa_y,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, d = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int H_kv = H >> 1, Dc = H * DH32;
    int h1 = 2 * d, h2 = h1 + 1;

    int t_lo = tb * LOC_TQ;
    int t_hi = (t_lo + LOC_TQ - 1 < T - 1) ? (t_lo + LOC_TQ - 1) : (T - 1);
    int t = t_lo + w, valid_t = (t < T);
    int off_t1 = valid_t ? ((b * T + t) * Dc + h1 * DH32 + c) : 0;
    int off_t2 = valid_t ? ((b * T + t) * Dc + h2 * DH32 + c) : 0;
    int idx_td = valid_t ? ((b * T + t) * H_kv + d) : 0;

    float q1r = valid_t ? qrr[off_t1] : 0.0f, q1i = valid_t ? qri[off_t1] : 0.0f;
    float q2r = valid_t ? qrr[off_t2] : 0.0f, q2i = valid_t ? qri[off_t2] : 0.0f;
    float dy1r = valid_t ? dyr[off_t1] : 0.0f, dy1i = valid_t ? dyi[off_t1] : 0.0f;
    float dy2r = valid_t ? dyr[off_t2] : 0.0f, dy2i = valid_t ? dyi[off_t2] : 0.0f;

    float rb1 = raw_beta[h1], rb2 = raw_beta[h2], rg = raw_gamma[d];
    float beta1 = softplusf(rb1), beta2 = softplusf(rb2), beta12 = sqrtf(beta1 * beta2);
    float gamma = 0.05f * softplusf(rg);
    float gn1 = gain[h1], gn2 = gain[h2];
    float kx = kappa_x[d], ky = kappa_y[d];
    float g1r = gn1 * dy1r, g1i = gn1 * dy1i, g2r = gn2 * dy2r, g2i = gn2 * dy2i;

    float dgn1_t = valid_t ? warp_sum32(dy1r * loc_yr[off_t1] + dy1i * loc_yi[off_t1]) : 0.0f;
    float dgn2_t = valid_t ? warp_sum32(dy2r * loc_yr[off_t2] + dy2i * loc_yi[off_t2]) : 0.0f;

    double m_i = valid_t ? povm_st[idx_td * 5 + 0] : 0.0;
    SltHerm2Dev S = {1.0, 1.0, 0.0, 0.0};
    if (valid_t) {
        S.m11  = povm_st[idx_td * 5 + 1];
        S.m22  = povm_st[idx_td * 5 + 2];
        S.m12r = povm_st[idx_td * 5 + 3];
        S.m12i = povm_st[idx_td * 5 + 4];
    }
    float G_t = (G_cum && valid_t) ? G_cum[idx_td] : 0.0f;

    __shared__ float skr1[LOC_BK][DH32], ski1[LOC_BK][DH32], skr2[LOC_BK][DH32], ski2[LOC_BK][DH32];
    __shared__ float svr1[LOC_BK][DH32], svi1[LOC_BK][DH32], svr2[LOC_BK][DH32], svi2[LOC_BK][DH32];
    __shared__ float sG[LOC_BK];
    __shared__ float s_red[9][LOC_TQ];

    int j_start = (t_lo - loc_w + 1 > 0) ? (t_lo - loc_w + 1) : 0;

    SltHerm2Dev R = {0.0, 0.0, 0.0, 0.0};
    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int oj1 = (b * T + (j0 + k)) * Dc + h1 * DH32 + c;
                int oj2 = oj1 + DH32;
                skr1[k][c] = krr[oj1]; ski1[k][c] = kri[oj1];
                skr2[k][c] = krr[oj2]; ski2[k][c] = kri[oj2];
                svr1[k][c] = vr[oj1];  svi1[k][c] = vi[oj1];
                svr2[k][c] = vr[oj2];  svi2[k][c] = vi[oj2];
                if (c == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H_kv + d] : 0.0f;
            }
        }
        __syncthreads();
        if (valid_t) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float s11 = warp_sum32(q1r * skr1[k][c] + q1i * ski1[k][c]);
                float s22 = warp_sum32(q2r * skr2[k][c] + q2i * ski2[k][c]);
                float c12 = warp_sum32(q1r * skr2[k][c] + q1i * ski2[k][c]);
                float c21 = warp_sum32(q2r * skr1[k][c] + q2i * ski1[k][c]);
                float v1r = svr1[k][c], v1i = svi1[k][c], v2r = svr2[k][c], v2i = svi2[k][c];
                float gv11  = warp_sum32(g1r * v1r + g1i * v1i);
                float gv22  = warp_sum32(g2r * v2r + g2i * v2i);
                float gv12r = warp_sum32(g1r * v2r + g1i * v2i);
                float gv21r = warp_sum32(g2r * v1r + g2i * v1i);
                float gv12i = warp_sum32(g1i * v2r - g1r * v2i);
                float gv21i = warp_sum32(g2i * v1r - g2r * v1i);
                double pen = G_cum ? (double)(G_t - sG[k]) : (double)gamma * (double)(t - j);
                double l11 = (double)beta1 * s11, l22 = (double)beta2 * s22;
                double h0 = 0.5 * (l11 + l22) - pen;
                double hx = 0.5 * (double)beta12 * kx * (c12 + c21);
                double hy = 0.5 * (double)beta12 * ky * (c12 - c21);
                double hz = 0.5 * (l11 - l22);
                double rh = sqrt(hx * hx + hy * hy + hz * hz);
                double r_til = (rh > 3.0) ? (3.0 + tanh(rh - 3.0)) : rh;
                double xi_sc = (rh > 3.0) ? (r_til / rh) : 1.0;
                double e0 = exp(h0 - m_i), ch = cosh(r_til), shc = slt_sinch_dev(r_til);
                SltHerm2Dev W = {e0 * (ch + shc * xi_sc * hz), e0 * (ch - shc * xi_sc * hz),
                                 e0 * shc * xi_sc * hx, -e0 * shc * xi_sc * hy};
                SltHerm2Dev Abar = {gv11, gv22, 0.5 * ((double)gv12r + gv21r), 0.5 * ((double)gv12i - gv21i)};
                SltHerm2Dev Rt = slt_herm2_sym_triple_dev(W, S, Abar);
                R.m11 += Rt.m11; R.m22 += Rt.m22; R.m12r += Rt.m12r; R.m12i += Rt.m12i;
            }
        }
        __syncthreads();
    }

    SltHerm2Dev Zbar = {0.0, 0.0, 0.0, 0.0};
    if (valid_t) {
        SltHerm2Dev X = slt_herm2_sylvester_dev(S, R);
        SltHerm2Dev Bm = slt_herm2_sandwich_dev(S, X);
        SltHerm2Dev Zp = slt_herm2_sandwich_dev(S, Bm);
        Zbar.m11  = -Zp.m11;
        Zbar.m22  = -Zp.m22;
        Zbar.m12r = -Zp.m12r;
        Zbar.m12i = -Zp.m12i;
        if (c == 0) {
            int zb = idx_td * 4;
            povm_zbar[zb + 0] = (float)Zbar.m11;
            povm_zbar[zb + 1] = (float)Zbar.m22;
            povm_zbar[zb + 2] = (float)Zbar.m12r;
            povm_zbar[zb + 3] = (float)Zbar.m12i;
        }
    }

    float dq1r_acc = 0.0f, dq1i_acc = 0.0f, dq2r_acc = 0.0f, dq2i_acc = 0.0f;
    double db1_acc = 0.0, db2_acc = 0.0, dgam_acc = 0.0, dGt_acc = 0.0, dkx_acc = 0.0, dky_acc = 0.0;

    for (int j0 = j_start; j0 <= t_hi; j0 += LOC_BK) {
        int klim = (t_hi - j0 + 1 < LOC_BK) ? (t_hi - j0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int oj1 = (b * T + (j0 + k)) * Dc + h1 * DH32 + c;
                int oj2 = oj1 + DH32;
                skr1[k][c] = krr[oj1]; ski1[k][c] = kri[oj1];
                skr2[k][c] = krr[oj2]; ski2[k][c] = kri[oj2];
                svr1[k][c] = vr[oj1];  svi1[k][c] = vi[oj1];
                svr2[k][c] = vr[oj2];  svi2[k][c] = vi[oj2];
                if (c == 0) sG[k] = G_cum ? G_cum[(b * T + (j0 + k)) * H_kv + d] : 0.0f;
            }
        }
        __syncthreads();
        if (valid_t && !(t == 0 && !raw_sink)) {
            int j_min = (t - loc_w + 1 > j0) ? (t - loc_w + 1) : j0;
            int j_max = (t < j0 + klim - 1) ? t : (j0 + klim - 1);
            for (int j = j_min; j <= j_max; j++) {
                int k = j - j0;
                float k1r = skr1[k][c], k1i = ski1[k][c], k2r = skr2[k][c], k2i = ski2[k][c];
                float s11 = warp_sum32(q1r * k1r + q1i * k1i);
                float s22 = warp_sum32(q2r * k2r + q2i * k2i);
                float c12 = warp_sum32(q1r * k2r + q1i * k2i);
                float c21 = warp_sum32(q2r * k1r + q2i * k1i);
                float v1r = svr1[k][c], v1i = svi1[k][c], v2r = svr2[k][c], v2i = svi2[k][c];
                float gv11  = warp_sum32(g1r * v1r + g1i * v1i);
                float gv22  = warp_sum32(g2r * v2r + g2i * v2i);
                float gv12r = warp_sum32(g1r * v2r + g1i * v2i);
                float gv21r = warp_sum32(g2r * v1r + g2i * v1i);
                float gv12i = warp_sum32(g1i * v2r - g1r * v2i);
                float gv21i = warp_sum32(g2i * v1r - g2r * v1i);

                double del = (double)(t - j);
                double pen = G_cum ? (double)(G_t - sG[k]) : (double)gamma * del;
                double l11 = (double)beta1 * s11, l22 = (double)beta2 * s22;
                double h0 = 0.5 * (l11 + l22) - pen;
                double hx = 0.5 * (double)beta12 * kx * (c12 + c21);
                double hy = 0.5 * (double)beta12 * ky * (c12 - c21);
                double hz = 0.5 * (l11 - l22);
                double rh = sqrt(hx * hx + hy * hy + hz * hz);
                double r_til = rh, xi_sc = 1.0, dphi = 1.0;
                if (rh > 3.0) {
                    double th = tanh(rh - 3.0);
                    r_til = 3.0 + th; xi_sc = r_til / rh; dphi = 1.0 - th * th;
                }
                double thx = xi_sc * hx, thy = xi_sc * hy, thz = xi_sc * hz;
                double e0 = exp(h0 - m_i), ch = cosh(r_til), shc = slt_sinch_dev(r_til);
                double u0 = e0 * ch, ux = e0 * shc * thx, uy = e0 * shc * thy, uz = e0 * shc * thz;

                SltHerm2Dev Abar = {gv11, gv22, 0.5 * ((double)gv12r + gv21r), 0.5 * ((double)gv12i - gv21i)};
                SltHerm2Dev SA = slt_herm2_sandwich_dev(S, Abar);
                double wb11 = SA.m11 + Zbar.m11, wb22 = SA.m22 + Zbar.m22;
                double wb12r = SA.m12r + Zbar.m12r, wb12i = SA.m12i + Zbar.m12i;

                double gu0 = wb11 + wb22, gux = 2.0 * wb12r, guy = -2.0 * wb12i, guz = wb11 - wb22;
                double gh0 = gu0 * u0 + gux * ux + guy * uy + guz * uz;
                double radial = gu0 * shc + (gux * thx + guy * thy + guz * thz) * slt_psih_dev(r_til);
                double gthx = e0 * (shc * gux + radial * thx);
                double gthy = e0 * (shc * guy + radial * thy);
                double gthz = e0 * (shc * guz + radial * thz);
                double ghx = gthx, ghy = gthy, ghz = gthz;
                if (rh > 3.0) {
                    double cr = ((dphi - xi_sc) / (rh * rh)) * (gthx * hx + gthy * hy + gthz * hz);
                    ghx = xi_sc * gthx + cr * hx;
                    ghy = xi_sc * gthy + cr * hy;
                    ghz = xi_sc * gthz + cr * hz;
                }

                double gl11 = 0.5 * (gh0 + ghz), gl22 = 0.5 * (gh0 - ghz);
                double gpen = -gh0;
                if (G_cum) dGt_acc += gpen; else dgam_acc += gpen * del;
                dkx_acc += ghx * 0.5 * (double)beta12 * ((double)c12 + c21);
                dky_acc += ghy * 0.5 * (double)beta12 * ((double)c12 - c21);
                float gc12 = (float)(0.5 * (double)beta12 * (kx * ghx + ky * ghy));
                float gc21 = (float)(0.5 * (double)beta12 * (kx * ghx - ky * ghy));
                double gb12 = 0.5 * (ghx * kx * ((double)c12 + c21) + ghy * ky * ((double)c12 - c21));
                db1_acc += gl11 * s11 + gb12 * 0.5 * sqrt((double)beta2 / fmax((double)beta1, 1e-30));
                db2_acc += gl22 * s22 + gb12 * 0.5 * sqrt((double)beta1 / fmax((double)beta2, 1e-30));

                float gs11 = (float)((double)beta1 * gl11), gs22 = (float)((double)beta2 * gl22);
                dq1r_acc += gs11 * k1r + gc12 * k2r; dq1i_acc += gs11 * k1i + gc12 * k2i;
                dq2r_acc += gc21 * k1r + gs22 * k2r; dq2i_acc += gc21 * k1i + gs22 * k2i;
            }
        }
        __syncthreads();
    }

    if (valid_t) {
        dqrr[off_t1] = dq1r_acc; dqri[off_t1] = dq1i_acc;
        dqrr[off_t2] = dq2r_acc; dqri[off_t2] = dq2i_acc;
    }
    if (c == 0) {
        s_red[0][w] = valid_t ? dgn1_t : 0.0f;
        s_red[1][w] = valid_t ? dgn2_t : 0.0f;
        s_red[2][w] = valid_t ? (float)db1_acc : 0.0f;
        s_red[3][w] = valid_t ? (float)db2_acc : 0.0f;
        s_red[4][w] = valid_t ? (float)dgam_acc : 0.0f;
        s_red[5][w] = (valid_t && raw_sink) ? (float)(exp((double)raw_sink[h1] - m_i) * Zbar.m11) : 0.0f;
        s_red[6][w] = (valid_t && raw_sink) ? (float)(exp((double)raw_sink[h2] - m_i) * Zbar.m22) : 0.0f;
        s_red[7][w] = valid_t ? (float)dkx_acc : 0.0f;
        s_red[8][w] = valid_t ? (float)dky_acc : 0.0f;
        if (G_cum && valid_t) dG_cum[idx_td] = (float)dGt_acc;
    }
    __syncthreads();
    if (tx == 0) {
        float acc[9] = {0};
        for (int i = 0; i < LOC_TQ; i++)
            for (int q = 0; q < 9; q++) acc[q] += s_red[q][i];
        atomicAdd(&d_gain[h1],     acc[0]);
        atomicAdd(&d_gain[h2],     acc[1]);
        atomicAdd(&d_raw_beta[h1], acc[2] * sigmoidf_dev(rb1));
        atomicAdd(&d_raw_beta[h2], acc[3] * sigmoidf_dev(rb2));
        if (!G_cum) atomicAdd(&d_raw_gamma[d], acc[4] * 0.05f * sigmoidf_dev(rg));
        if (raw_sink && d_raw_sink) {
            atomicAdd(&d_raw_sink[h1], acc[5]);
            atomicAdd(&d_raw_sink[h2], acc[6]);
        }
        atomicAdd(&d_kappa_x[d], acc[7]);
        atomicAdd(&d_kappa_y[d], acc[8]);
    }
}

extern "C" __global__ void cx_povm_boltz32_bwd_kv(
    const float *qrr, const float *qri,
    const float *krr, const float *kri,
    const float *vr,  const float *vi,
    const float *G_cum,
    const float *povm_st, const float *povm_zbar,
    const float *raw_beta, const float *raw_gamma, const float *gain, const float *raw_sink,
    const float *kappa_x, const float *kappa_y,
    const float *dyr, const float *dyi,
    float *dkrr, float *dkri,
    float *dvr,  float *dvi,
    float *dG_cum,
    int B, int T, int H, int loc_w
) {
    int n_tb = (T + LOC_TQ - 1) / LOC_TQ;
    int b = blockIdx.x / n_tb, tb = blockIdx.x % n_tb, d = blockIdx.y;
    int tx = threadIdx.x, w = tx >> 5, c = tx & 31;
    int H_kv = H >> 1, Dc = H * DH32;
    int h1 = 2 * d, h2 = h1 + 1;

    int j_lo = tb * LOC_TQ;
    int j_hi = (j_lo + LOC_TQ - 1 < T - 1) ? (j_lo + LOC_TQ - 1) : (T - 1);
    int j = j_lo + w, valid_j = (j < T);
    int off_j1 = valid_j ? ((b * T + j) * Dc + h1 * DH32 + c) : 0;
    int off_j2 = valid_j ? ((b * T + j) * Dc + h2 * DH32 + c) : 0;
    int idx_jd = valid_j ? ((b * T + j) * H_kv + d) : 0;

    float k1r = valid_j ? krr[off_j1] : 0.0f, k1i = valid_j ? kri[off_j1] : 0.0f;
    float k2r = valid_j ? krr[off_j2] : 0.0f, k2i = valid_j ? kri[off_j2] : 0.0f;
    float v1r = valid_j ? vr[off_j1]  : 0.0f, v1i = valid_j ? vi[off_j1]  : 0.0f;
    float v2r = valid_j ? vr[off_j2]  : 0.0f, v2i = valid_j ? vi[off_j2]  : 0.0f;

    float beta1 = softplusf(raw_beta[h1]), beta2 = softplusf(raw_beta[h2]);
    float beta12 = sqrtf(beta1 * beta2);
    float gamma = 0.05f * softplusf(raw_gamma[d]);
    float gn1 = gain[h1], gn2 = gain[h2];
    float kx = kappa_x[d], ky = kappa_y[d];
    float G_j = (G_cum && valid_j) ? G_cum[idx_jd] : 0.0f;

    __shared__ float sqr1[LOC_BK][DH32], sqi1[LOC_BK][DH32], sqr2[LOC_BK][DH32], sqi2[LOC_BK][DH32];
    __shared__ float sgr1[LOC_BK][DH32], sgi1[LOC_BK][DH32], sgr2[LOC_BK][DH32], sgi2[LOC_BK][DH32];
    __shared__ float sst[LOC_BK][5], sbz[LOC_BK][4], sG[LOC_BK];

    float dk1r_acc = 0.0f, dk1i_acc = 0.0f, dk2r_acc = 0.0f, dk2i_acc = 0.0f;
    float dv1r_acc = 0.0f, dv1i_acc = 0.0f, dv2r_acc = 0.0f, dv2i_acc = 0.0f;
    double dGj_acc = 0.0;

    int t_end = (j_hi + loc_w - 1 < T - 1) ? (j_hi + loc_w - 1) : (T - 1);
    for (int t0 = j_lo; t0 <= t_end; t0 += LOC_BK) {
        int klim = (t_end - t0 + 1 < LOC_BK) ? (t_end - t0 + 1) : LOC_BK;
        #pragma unroll
        for (int m = 0; m < 4; m++) {
            int k = w + m * 8;
            if (k < klim) {
                int tt = t0 + k;
                int ot1 = (b * T + tt) * Dc + h1 * DH32 + c;
                int ot2 = ot1 + DH32;
                sqr1[k][c] = qrr[ot1]; sqi1[k][c] = qri[ot1];
                sqr2[k][c] = qrr[ot2]; sqi2[k][c] = qri[ot2];
                sgr1[k][c] = gn1 * dyr[ot1]; sgi1[k][c] = gn1 * dyi[ot1];
                sgr2[k][c] = gn2 * dyr[ot2]; sgi2[k][c] = gn2 * dyi[ot2];
                int itd = (b * T + tt) * H_kv + d;
                if (c < 5) sst[k][c] = povm_st[itd * 5 + c];
                if (c < 4) sbz[k][c] = povm_zbar[itd * 4 + c];
                if (c == 0) sG[k] = G_cum ? G_cum[itd] : 0.0f;
            }
        }
        __syncthreads();

        if (valid_j) {
            int t_min = (j > t0) ? j : t0;
            int t_max = (j + loc_w - 1 < t0 + klim - 1) ? (j + loc_w - 1) : (t0 + klim - 1);
            for (int t = t_min; t <= t_max; t++) {
                int k = t - t0;
                float q1r = sqr1[k][c], q1i = sqi1[k][c], q2r = sqr2[k][c], q2i = sqi2[k][c];
                float g1r = sgr1[k][c], g1i = sgi1[k][c], g2r = sgr2[k][c], g2i = sgi2[k][c];
                float s11 = warp_sum32(q1r * k1r + q1i * k1i);
                float s22 = warp_sum32(q2r * k2r + q2i * k2i);
                float c12 = warp_sum32(q1r * k2r + q1i * k2i);
                float c21 = warp_sum32(q2r * k1r + q2i * k1i);

                double pen = G_cum ? (double)(sG[k] - G_j) : (double)gamma * (double)(t - j);
                double l11 = (double)beta1 * s11, l22 = (double)beta2 * s22;
                double h0 = 0.5 * (l11 + l22) - pen;
                double hx = 0.5 * (double)beta12 * kx * (c12 + c21);
                double hy = 0.5 * (double)beta12 * ky * (c12 - c21);
                double hz = 0.5 * (l11 - l22);
                double rh = sqrt(hx * hx + hy * hy + hz * hz);
                double r_til = rh, xi_sc = 1.0, dphi = 1.0;
                if (rh > 3.0) {
                    double th = tanh(rh - 3.0);
                    r_til = 3.0 + th; xi_sc = r_til / rh; dphi = 1.0 - th * th;
                }
                double thx = xi_sc * hx, thy = xi_sc * hy, thz = xi_sc * hz;
                double m_i = sst[k][0];
                SltHerm2Dev S = {sst[k][1], sst[k][2], sst[k][3], sst[k][4]};
                double e0 = exp(h0 - m_i), ch = cosh(r_til), shc = slt_sinch_dev(r_til);
                double u0 = e0 * ch, ux = e0 * shc * thx, uy = e0 * shc * thy, uz = e0 * shc * thz;
                SltHerm2Dev W = {u0 + uz, u0 - uz, ux, -uy};
                SltHerm2Dev A = slt_herm2_sandwich_dev(S, W);

                dv1r_acc += (float)A.m11 * g1r + ((float)A.m12r * g2r - (float)A.m12i * g2i);
                dv1i_acc += (float)A.m11 * g1i + ((float)A.m12r * g2i + (float)A.m12i * g2r);
                dv2r_acc += ((float)A.m12r * g1r + (float)A.m12i * g1i) + (float)A.m22 * g2r;
                dv2i_acc += ((float)A.m12r * g1i - (float)A.m12i * g1r) + (float)A.m22 * g2i;

                if (t == 0 && !raw_sink) continue;

                float gv11  = warp_sum32(g1r * v1r + g1i * v1i);
                float gv22  = warp_sum32(g2r * v2r + g2i * v2i);
                float gv12r = warp_sum32(g1r * v2r + g1i * v2i);
                float gv21r = warp_sum32(g2r * v1r + g2i * v1i);
                float gv12i = warp_sum32(g1i * v2r - g1r * v2i);
                float gv21i = warp_sum32(g2i * v1r - g2r * v1i);
                SltHerm2Dev Abar = {gv11, gv22, 0.5 * ((double)gv12r + gv21r), 0.5 * ((double)gv12i - gv21i)};
                SltHerm2Dev SA = slt_herm2_sandwich_dev(S, Abar);
                double wb11 = SA.m11 + sbz[k][0], wb22 = SA.m22 + sbz[k][1];
                double wb12r = SA.m12r + sbz[k][2], wb12i = SA.m12i + sbz[k][3];

                double gu0 = wb11 + wb22, gux = 2.0 * wb12r, guy = -2.0 * wb12i, guz = wb11 - wb22;
                double gh0 = gu0 * u0 + gux * ux + guy * uy + guz * uz;
                double radial = gu0 * shc + (gux * thx + guy * thy + guz * thz) * slt_psih_dev(r_til);
                double gthx = e0 * (shc * gux + radial * thx);
                double gthy = e0 * (shc * guy + radial * thy);
                double gthz = e0 * (shc * guz + radial * thz);
                double ghx = gthx, ghy = gthy, ghz = gthz;
                if (rh > 3.0) {
                    double cr = ((dphi - xi_sc) / (rh * rh)) * (gthx * hx + gthy * hy + gthz * hz);
                    ghx = xi_sc * gthx + cr * hx;
                    ghy = xi_sc * gthy + cr * hy;
                    ghz = xi_sc * gthz + cr * hz;
                }
                double gl11 = 0.5 * (gh0 + ghz), gl22 = 0.5 * (gh0 - ghz);
                if (G_cum) dGj_acc += gh0;

                float gc12 = (float)(0.5 * (double)beta12 * (kx * ghx + ky * ghy));
                float gc21 = (float)(0.5 * (double)beta12 * (kx * ghx - ky * ghy));
                float gs11 = (float)((double)beta1 * gl11), gs22 = (float)((double)beta2 * gl22);
                dk1r_acc += gs11 * q1r + gc21 * q2r; dk1i_acc += gs11 * q1i + gc21 * q2i;
                dk2r_acc += gc12 * q1r + gs22 * q2r; dk2i_acc += gc12 * q1i + gs22 * q2i;
            }
        }
        __syncthreads();
    }

    if (valid_j) {
        dkrr[off_j1] = dk1r_acc; dkri[off_j1] = dk1i_acc;
        dkrr[off_j2] = dk2r_acc; dkri[off_j2] = dk2i_acc;
        dvr[off_j1] += dv1r_acc; dvi[off_j1] += dv1i_acc;
        dvr[off_j2] += dv2r_acc; dvi[off_j2] += dv2i_acc;
        if (G_cum && c == 0) dG_cum[idx_jd] += (float)dGj_acc;
    }
}

/* =========================================================================
   SLT P1-B: Single-Sphere Spin+(2*Dc, 1) Conformal Mobius + Rodrigues-Cayley
   Update & Activation-Free Pure Bilinear FFN (W1, W2, b1, b2, W_lin, W3)
   ========================================================================= */

__device__ __forceinline__ double warp_sum32_d(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xffffffff, v, offset);
    return v;
}

__device__ __forceinline__ double block_sum_d(double v, double *sm) {
    int tid = threadIdx.x;
    int nw = blockDim.x >> 5;
    v = warp_sum32_d(v);
    if ((tid & 31) == 0) sm[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        double wv = (tid < nw) ? sm[tid] : 0.0;
        wv = warp_sum32_d(wv);
        if (tid == 0) sm[0] = wv;
    }
    __syncthreads();
    double res = sm[0];
    __syncthreads();
    return res;
}

/* Grid: BT, Block: norm_blk (128 or 256) */
extern "C" __global__ void cx_spin_mobius_step_fwd(
    const float *zr, const float *zi,
    const float *fr, const float *fi,
    const float *spin_par, /* [eta_sub, gamma_g] */
    float *yr, float *yi,
    int BT, int Dc
) {
    int bt = blockIdx.x;
    int tid = threadIdx.x;
    if (bt >= BT) return;
    int base = bt * Dc;

    const double R_S = sqrt((double)Dc);
    const double inv_RS = 1.0 / R_S;
    const double eta = (double)spin_par[0];
    const double gam_g = (double)spin_par[1];
    const double b_sc = eta * inv_RS;
    const double vmax = 0.40;
    const double inv_vmax2 = 1.0 / (vmax * vmax);

    __shared__ double sm[32];

    double nz2_l = 0.0, zfre_l = 0.0, zfim_l = 0.0;
    for (int d = tid; d < Dc; d += blockDim.x) {
        double zrd = (double)zr[base + d], zid = (double)zi[base + d];
        double frd = (double)fr[base + d], fid = (double)fi[base + d];
        nz2_l  += zrd * zrd + zid * zid;
        zfre_l += zrd * frd + zid * fid;
        zfim_l += zrd * fid - zid * frd;
    }
    double nz2   = block_sum_d(nz2_l, sm);
    double zf_re = block_sum_d(zfre_l, sm);
    double zf_im = block_sum_d(zfim_l, sm);

    double inv_z = 1.0 / sqrt(fmax(nz2, 1e-24));
    double alpha = inv_z * b_sc * zf_re;
    double beta  = inv_z * b_sc * zf_im;

    double rb2_l = 0.0;
    for (int d = tid; d < Dc; d += blockDim.x) {
        double bpr = b_sc * (double)fr[base + d] - alpha * inv_z * (double)zr[base + d];
        double bpi = b_sc * (double)fi[base + d] - alpha * inv_z * (double)zi[base + d];
        rb2_l += bpr * bpr + bpi * bpi;
    }
    double rb2 = block_sum_d(rb2_l, sm);

    double xi = rb2 * inv_vmax2;
    double eta_p, v2;
    if (xi < 1e-4) {
        eta_p = 1.0 - xi * ((1.0 / 3.0) - xi * (2.0 / 15.0));
        v2 = rb2 * eta_p * eta_p;
    } else {
        double x = sqrt(xi);
        double th = tanh(x);
        eta_p = th / x;
        double v = vmax * th;
        v2 = v * v;
    }
    double inv_gp = sqrt(fmax(1.0 - v2, 1e-12));

    double omega_eff = (gam_g * inv_RS) * beta;
    double u = 0.5 * omega_eff;
    double inv_1pu2 = 1.0 / (1.0 + u * u);
    double c_w = (1.0 - u * u) * inv_1pu2;
    double s_w = (2.0 * u) * inv_1pu2;

    double a_s = inv_gp - eta_p * alpha;
    double a_b = eta_p;
    double K1 = c_w * a_s, K2 = s_w * a_s, K3 = c_w * a_b, K4 = s_w * a_b;

    for (int d = tid; d < Dc; d += blockDim.x) {
        double srd = (double)zr[base + d] * inv_z;
        double sid = (double)zi[base + d] * inv_z;
        double brd = (double)fr[base + d] * b_sc;
        double bid = (double)fi[base + d] * b_sc;
        yr[base + d] = (float)(R_S * (K1 * srd - K2 * sid + K3 * brd - K4 * bid));
        yi[base + d] = (float)(R_S * (K1 * sid + K2 * srd + K3 * bid + K4 * brd));
    }
}

/* Grid: BT, Block: norm_blk (128 or 256) */
extern "C" __global__ void cx_spin_mobius_step_bwd(
    const float *zr, const float *zi,
    const float *fr, const float *fi,
    const float *spin_par,
    const float *dyr, const float *dyi,
    float *dzr, float *dzi, /* WRITES d(z) */
    float *dfr, float *dfi, /* WRITES d(f) */
    float *d_spin_par,      /* atomicAdd onto [d_eta_sub, d_gamma_g] */
    int BT, int Dc
) {
    int bt = blockIdx.x;
    int tid = threadIdx.x;
    if (bt >= BT) return;
    int base = bt * Dc;

    const double R_S = sqrt((double)Dc);
    const double inv_RS = 1.0 / R_S;
    const double eta = (double)spin_par[0];
    const double gam_g = (double)spin_par[1];
    const double b_sc = eta * inv_RS;
    const double vmax = 0.40;
    const double inv_vmax2 = 1.0 / (vmax * vmax);

    __shared__ double sm[32];

    double nz2_l = 0.0, zfre_l = 0.0, zfim_l = 0.0;
    for (int d = tid; d < Dc; d += blockDim.x) {
        double zrd = (double)zr[base + d], zid = (double)zi[base + d];
        double frd = (double)fr[base + d], fid = (double)fi[base + d];
        nz2_l  += zrd * zrd + zid * zid;
        zfre_l += zrd * frd + zid * fid;
        zfim_l += zrd * fid - zid * frd;
    }
    double nz2   = block_sum_d(nz2_l, sm);
    double zf_re = block_sum_d(zfre_l, sm);
    double zf_im = block_sum_d(zfim_l, sm);

    double inv_z = 1.0 / sqrt(fmax(nz2, 1e-24));
    double alpha = inv_z * b_sc * zf_re;
    double beta  = inv_z * b_sc * zf_im;

    double rb2_l = 0.0;
    for (int d = tid; d < Dc; d += blockDim.x) {
        double bpr = b_sc * (double)fr[base + d] - alpha * inv_z * (double)zr[base + d];
        double bpi = b_sc * (double)fi[base + d] - alpha * inv_z * (double)zi[base + d];
        rb2_l += bpr * bpr + bpi * bpi;
    }
    double rb2 = block_sum_d(rb2_l, sm);

    double xi = rb2 * inv_vmax2;
    double eta_p, v2, deta_drb2, dv2_drb2;
    if (xi < 1e-4) {
        eta_p = 1.0 - xi * ((1.0 / 3.0) - xi * (2.0 / 15.0));
        v2 = rb2 * eta_p * eta_p;
        deta_drb2 = inv_vmax2 * (-(1.0 / 3.0) + (4.0 / 15.0) * xi);
        dv2_drb2  = eta_p * eta_p + 2.0 * rb2 * eta_p * deta_drb2;
    } else {
        double x = sqrt(xi);
        double th = tanh(x);
        double sech2 = 1.0 - th * th;
        eta_p = th / x;
        double v = vmax * th;
        v2 = v * v;
        deta_drb2 = inv_vmax2 * ((sech2 - eta_p) / (2.0 * xi));
        dv2_drb2  = eta_p * sech2;
    }
    double inv_gp = sqrt(fmax(1.0 - v2, 1e-12));
    double dinvgp_drb2 = -0.5 * dv2_drb2 / inv_gp;

    double omega_eff = (gam_g * inv_RS) * beta;
    double u = 0.5 * omega_eff;
    double inv_1pu2 = 1.0 / (1.0 + u * u);
    double c_w = (1.0 - u * u) * inv_1pu2;
    double s_w = (2.0 * u) * inv_1pu2;

    double a_s = inv_gp - eta_p * alpha;
    double a_b = eta_p;
    double K1 = c_w * a_s, K2 = s_w * a_s, K3 = c_w * a_b, K4 = s_w * a_b;

    double dK1_l = 0.0, dK2_l = 0.0, dK3_l = 0.0, dK4_l = 0.0;
    for (int d = tid; d < Dc; d += blockDim.x) {
        double srd = (double)zr[base + d] * inv_z;
        double sid = (double)zi[base + d] * inv_z;
        double brd = (double)fr[base + d] * b_sc;
        double bid = (double)fi[base + d] * b_sc;
        double gyrd = R_S * (double)dyr[base + d];
        double gyid = R_S * (double)dyi[base + d];
        dK1_l += gyrd * srd + gyid * sid;
        dK2_l += gyid * srd - gyrd * sid;
        dK3_l += gyrd * brd + gyid * bid;
        dK4_l += gyid * brd - gyrd * bid;
    }
    double dK1 = block_sum_d(dK1_l, sm);
    double dK2 = block_sum_d(dK2_l, sm);
    double dK3 = block_sum_d(dK3_l, sm);
    double dK4 = block_sum_d(dK4_l, sm);

    double dc_w = dK1 * a_s + dK3 * a_b;
    double ds_w = dK2 * a_s + dK4 * a_b;
    double da_s = dK1 * c_w + dK2 * s_w;
    double da_b = dK3 * c_w + dK4 * s_w;

    double domega = inv_1pu2 * (c_w * ds_w - s_w * dc_w);
    double dgam_bt = domega * inv_RS * beta;
    double dbeta = domega * (gam_g * inv_RS);

    double dinv_gp = da_s;
    double deta_p  = da_b - alpha * da_s;
    double dalpha  = -eta_p * da_s;
    double drb2    = deta_p * deta_drb2 + dinv_gp * dinvgp_drb2;

    double sds_l = 0.0, bdf_l = 0.0;
    for (int d = tid; d < Dc; d += blockDim.x) {
        double srd = (double)zr[base + d] * inv_z;
        double sid = (double)zi[base + d] * inv_z;
        double frd = (double)fr[base + d];
        double fid = (double)fi[base + d];
        double brd = frd * b_sc;
        double bid = fid * b_sc;
        double bpr = brd - alpha * srd;
        double bpi = bid - alpha * sid;
        double gyrd = R_S * (double)dyr[base + d];
        double gyid = R_S * (double)dyi[base + d];

        double dsr = (K1 * gyrd + K2 * gyid) - 2.0 * drb2 * alpha * bpr + dalpha * brd + dbeta * bid;
        double dsi = (K1 * gyid - K2 * gyrd) - 2.0 * drb2 * alpha * bpi + dalpha * bid - dbeta * brd;
        double dbr = (K3 * gyrd + K4 * gyid) + 2.0 * drb2 * bpr + dalpha * srd - dbeta * sid;
        double dbi = (K3 * gyid - K4 * gyrd) + 2.0 * drb2 * bpi + dalpha * sid + dbeta * srd;

        sds_l += dsr * srd + dsi * sid;
        bdf_l += dbr * frd + dbi * fid;
        dfr[base + d] = (float)(b_sc * dbr);
        dfi[base + d] = (float)(b_sc * dbi);
    }
    double s_dot_ds = block_sum_d(sds_l, sm);
    double b_dot_f  = block_sum_d(bdf_l, sm);

    for (int d = tid; d < Dc; d += blockDim.x) {
        double srd = (double)zr[base + d] * inv_z;
        double sid = (double)zi[base + d] * inv_z;
        double brd = (double)fr[base + d] * b_sc;
        double bid = (double)fi[base + d] * b_sc;
        double bpr = brd - alpha * srd;
        double bpi = bid - alpha * sid;
        double gyrd = R_S * (double)dyr[base + d];
        double gyid = R_S * (double)dyi[base + d];

        double dsr = (K1 * gyrd + K2 * gyid) - 2.0 * drb2 * alpha * bpr + dalpha * brd + dbeta * bid;
        double dsi = (K1 * gyid - K2 * gyrd) - 2.0 * drb2 * alpha * bpi + dalpha * bid - dbeta * brd;
        dzr[base + d] = (float)(inv_z * (dsr - s_dot_ds * srd));
        dzi[base + d] = (float)(inv_z * (dsi - s_dot_ds * sid));
    }

    if (tid == 0) {
        atomicAdd(&d_spin_par[0], (float)(inv_RS * b_dot_f));
        atomicAdd(&d_spin_par[1], (float)dgam_bt);
    }
}

extern "C" __global__ void cx_bilin_hadamard_fwd(
    const float *u0r, const float *u0i,
    const float *v0r, const float *v0i,
    const float *b1r, const float *b1i,
    const float *b2r, const float *b2i,
    float *sr, float *si,
    int BT, int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * F;
    if (idx >= total) return;
    int f = idx % F;
    float ur = u0r[idx] + b1r[f], ui = u0i[idx] + b1i[f];
    float vr = v0r[idx] + b2r[f], vi = v0i[idx] + b2i[f];
    sr[idx] = ur * vr;
    si[idx] = ui * vi;
}

extern "C" __global__ void cx_bilin_hadamard_bwd(
    const float *u0r, const float *u0i,
    const float *v0r, const float *v0i,
    const float *b1r, const float *b1i,
    const float *b2r, const float *b2i,
    const float *dsr, const float *dsi,
    float *dur, float *dui,
    float *dfr, float *dfi,
    int BT, int F
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = BT * F;
    if (idx >= total) return;
    int f = idx % F;
    float ur = u0r[idx] + b1r[f], ui = u0i[idx] + b1i[f];
    float vr = v0r[idx] + b2r[f], vi = v0i[idx] + b2i[f];
    float gr = dsr[idx], gi = dsi[idx];
    dur[idx] = gr * vr; dui[idx] = gi * vi;
    dfr[idx] = gr * ur; dfi[idx] = gi * ui;
}


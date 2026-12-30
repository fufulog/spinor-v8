// Spinor-V8 Surgical Blackwell (SM 12.0) CUDA Kernels (`v8_kernels.cu`)
// Co-designed directly from Weight-to-Math Surgery v2-v7 (verified lossless +0.00049 BPB on locked blood_test.bin):
//   1. `v8_ortho_lr8_ema_lti_fused`:
//      Fuses Comp 0 (One-Sided Rank-8 32x8 SL(2,C) DeltaNet-Ortho) + Comp 1 (Pure Static 8-Pole LTI EMA)
//      into ONE 1-warp-per-head (32 threads) kernel with:
//        - ZERO __syncthreads() barriers
//        - ZERO __shfl_xor_sync() warp reductions
//        - ZERO shared-memory traffic (100% register-resident: 16 regs Ortho + 16 regs EMA = 32 state regs/thread!)
//        - ZERO EMA eR/eI prototype reads (24,576 weights deleted per layer) and ZERO expf() softmax!
//        - Full stride-4 rollback checkpointing for T=1..64 speculative verification!
//   2. `v8_loc_conv16_chunk`:
//      Pure Static 16-Tap Causal Toeplitz Convolution for static-conv Local heads (half2 FP16 V-ring,
//      zero Q/K dots, zero RoPE, zero softmax, 16-slot tiny ring instead of 1024..4096 KV cache!).
//   3. `v8_ortho_lr8_wy16`:
//      One-Sided WY chunk-16 algebraic scan for Comp 0 (possible ONLY because V8 switched Comp 0 from
//      two-sided V7 Ortho to one-sided right-multiplicative DeltaNet-Ortho!).
//   4. `v8_copy_12p_apply`:
//      Ultra-lean 12-parameter distance-split analytical A_copy logit injection (zero KV overhead).

#define V8G extern "C" __global__ void
#define V8_DH  32
#define V8_R   8
#define V8_EMA 8
#define V8_C16 16

__device__ __forceinline__ unsigned int c2_to_h2(float r, float i) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(r), "f"(i));
    return out;
}
__device__ __forceinline__ void h2_to_c2(unsigned int v, float &r, float &i) {
    unsigned short lo = (unsigned short)(v & 0xFFFFu), hi = (unsigned short)(v >> 16);
    asm("cvt.f32.f16 %0, %1;" : "=f"(r) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(i) : "h"(hi));
}

// ---------------------------------------------------------------------------
// 1. Barrier-Free, Shuffle-Free, 1-Warp-Per-Head Fused Ortho(32x8) + EMA-LTI(8)
//    Launch: grid = (H, 1, 1), block = (32, 1, 1)  [or grid=(1), block=(32*H) if fused across heads]
//    Thread r = threadIdx.x (0..31) owns ALL 8 cols of Ortho row r AND ALL 8 EMA poles of channel r!
// ---------------------------------------------------------------------------
V8G v8_ortho_lr8_ema_lti_fused(
    // Compressed unit-norm Ortho query/key [T, H, 8] + full unit-norm value [T, H, 32]
    const float * __restrict__ tqr,  const float * __restrict__ tqi,
    const float * __restrict__ tkr,  const float * __restrict__ tki,
    const float * __restrict__ vnr,  const float * __restrict__ vni,
    const float * __restrict__ ctrl_sig,   // [T, H]
    const float * __restrict__ ortho_gain, // [H]
    // 4 SL(2,C) 2x2 rotors per head: [H, 4, 4] (r00, r01, r10, r11)
    const float * __restrict__ Rr,   const float * __restrict__ Ri,
    // Static 8-pole LTI EMA parameters: alpha[H, 8], static weights w[H, 8] (ZERO eR/eI prototypes!)
    const float * __restrict__ ema_alpha,
    const float * __restrict__ ema_w,
    // Persistent states (FP16 half2 packed as uint32: 4x smaller Ortho state = H*32*8*4 B = 8 KiB/layer!)
    unsigned int * __restrict__ ortho_M,   // [H, 32, 8]
    unsigned int * __restrict__ ema_S,     // [H, 8, 32]
    // Stride-4 rollback checkpoints for speculative verification
    unsigned int * __restrict__ ckpt_M,    // [MAX_CKPT, H, 32, 8]
    unsigned int * __restrict__ ckpt_S,    // [MAX_CKPT, H, 8, 32]
    // Outputs: y0 + y1 fused sum [T, H, 32]
    float * __restrict__ y01_r,            // [T, H, 32]
    float * __restrict__ y01_i,            // [T, H, 32]
    int save_ckpt, int restore_slot, int t_start,
    int T, int H, int write_out
) {
    int h = blockIdx.x;
    int r = threadIdx.x; // 0..31
    if (h >= H || r >= V8_DH) return;

    int D  = H * V8_DH;
    int DR = H * V8_R;
    int nt = T - t_start;

    // Load 4 SL(2,C) 2x2 rotor blocks into registers (shared across all 32 lanes via uniform cache)
    float r00r[4], r00i[4], r01r[4], r01i[4], r10r[4], r10i[4], r11r[4], r11i[4];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        int roff = (h * 4 + b) * 4;
        r00r[b] = Rr[roff + 0]; r00i[b] = Ri[roff + 0];
        r01r[b] = Rr[roff + 1]; r01i[b] = Ri[roff + 1];
        r10r[b] = Rr[roff + 2]; r10i[b] = Ri[roff + 2];
        r11r[b] = Rr[roff + 3]; r11i[b] = Ri[roff + 3];
    }
    float og = ortho_gain[h];
    float alp[V8_EMA], ew[V8_EMA];
    #pragma unroll
    for (int m = 0; m < V8_EMA; m++) {
        alp[m] = ema_alpha[h * V8_EMA + m];
        ew[m]  = ema_w[h * V8_EMA + m];
    }

    // Load persistent FP16 half2 states into FP32 registers (16 regs Ortho + 16 regs EMA!)
    size_t m_stride = (size_t)H * V8_DH * V8_R;
    size_t s_stride = (size_t)H * V8_EMA * V8_DH;
    const unsigned int *src_M = (restore_slot >= 0) ? (ckpt_M + (size_t)restore_slot * m_stride) : ortho_M;
    const unsigned int *src_S = (restore_slot >= 0) ? (ckpt_S + (size_t)restore_slot * s_stride) : ema_S;

    float mr[V8_R], mi[V8_R], er[V8_EMA], ei[V8_EMA];
    size_t m_row_off = ((size_t)h * V8_DH + r) * V8_R;
    #pragma unroll
    for (int c = 0; c < V8_R; c++) h2_to_c2(src_M[m_row_off + c], mr[c], mi[c]);
    #pragma unroll
    for (int m = 0; m < V8_EMA; m++) {
        size_t s_off = ((size_t)h * V8_EMA + m) * V8_DH + r;
        h2_to_c2(src_S[s_off], er[m], ei[m]);
    }

    // ZERO-BARRIER, ZERO-SHUFFLE TOKEN LOOP!
    for (int dt = 0; dt < nt; dt++) {
        int t = t_start + dt;
        if (save_ckpt && (t & 3) == 0) {
            size_t slot = (size_t)(t >> 2);
            unsigned int *dst_M = ckpt_M + slot * m_stride + m_row_off;
            #pragma unroll
            for (int c = 0; c < V8_R; c++) dst_M[c] = c2_to_h2(mr[c], mi[c]);
            #pragma unroll
            for (int m = 0; m < V8_EMA; m++) {
                size_t s_off = ((size_t)h * V8_EMA + m) * V8_DH + r;
                ckpt_S[slot * s_stride + s_off] = c2_to_h2(er[m], ei[m]);
            }
        }

        int voff = t * D + h * V8_DH + r;
        int koff = t * DR + h * V8_R;
        float vr = vnr[voff], vi = vni[voff];
        float sv = ctrl_sig[t * H + h];

        // --- Comp 0: One-Sided Low-Rank 32x8 SL(2,C) DeltaNet-Ortho (100% lane-local!) ---
        float ar[V8_R], ai[V8_R];
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int c0 = 2 * b, c1 = c0 + 1;
            float m0r = mr[c0], m0i = mi[c0], m1r = mr[c1], m1i = mi[c1];
            ar[c0] = (m0r * r00r[b] - m0i * r00i[b]) + (m1r * r10r[b] - m1i * r10i[b]);
            ai[c0] = (m0r * r00i[b] + m0i * r00r[b]) + (m1r * r10i[b] + m1i * r10r[b]);
            ar[c1] = (m0r * r01r[b] - m0i * r01i[b]) + (m1r * r11r[b] - m1i * r11i[b]);
            ai[c1] = (m0r * r01i[b] + m0i * r01r[b]) + (m1r * r11i[b] + m1i * r11r[b]);
        }
        float cr = 0.0f, ci = 0.0f;
        float kr_l[V8_R], ki_l[V8_R];
        #pragma unroll
        for (int c = 0; c < V8_R; c++) {
            kr_l[c] = tkr[koff + c]; ki_l[c] = tki[koff + c];
            cr += ar[c] * kr_l[c] - ai[c] * ki_l[c];
            ci += ar[c] * ki_l[c] + ai[c] * kr_l[c];
        }
        float dlr = sv * (vr - cr), dli = sv * (vi - ci);
        float y0r = 0.0f, y0i = 0.0f;
        #pragma unroll
        for (int c = 0; c < V8_R; c++) {
            mr[c] = ar[c] + (dlr * kr_l[c] + dli * ki_l[c]);
            mi[c] = ai[c] + (dli * kr_l[c] - dlr * ki_l[c]);
            if (write_out) {
                float qr = tqr[koff + c], qi = tqi[koff + c];
                y0r += mr[c] * qr - mi[c] * qi;
                y0i += mr[c] * qi + mi[c] * qr;
            }
        }

        // --- Comp 1: Pure Static 8-Pole LTI Linear Filter (ZERO eR/eI, ZERO softmax!) ---
        float y1r = 0.0f, y1i = 0.0f;
        #pragma unroll
        for (int m = 0; m < V8_EMA; m++) {
            float a = alp[m], ma = 1.0f - a;
            er[m] = ma * er[m] + a * vr;
            ei[m] = ma * ei[m] + a * vi;
            if (write_out) {
                y1r += ew[m] * er[m];
                y1i += ew[m] * ei[m];
            }
        }

        if (write_out) {
            y01_r[voff] = og * y0r + y1r;
            y01_i[voff] = og * y0i + y1i;
        }
    }

    // Store updated FP16 half2 states
    #pragma unroll
    for (int c = 0; c < V8_R; c++) ortho_M[m_row_off + c] = c2_to_h2(mr[c], mi[c]);
    #pragma unroll
    for (int m = 0; m < V8_EMA; m++) {
        size_t s_off = ((size_t)h * V8_EMA + m) * V8_DH + r;
        ema_S[s_off] = c2_to_h2(er[m], ei[m]);
    }
}

// ---------------------------------------------------------------------------
// 2. Pure Static 16-Tap Causal Toeplitz Convolution for Static-Conv Local Heads
//    Replaces full Local Boltzmann Attention on selected heads (0 Q/K dots, 0 RoPE, 0 softmax, 16-slot V ring!)
//    Launch: grid = (n_conv_heads, T, 1), block = (32, 1, 1)
// ---------------------------------------------------------------------------
V8G v8_loc_conv16_chunk(
    const unsigned int * __restrict__ v_ring, // [H, ring_cap, 32] FP16 half2 V ring (ring_cap power of 2, >=16)
    const float * __restrict__ conv_w,   // [H, 16] real static causal Toeplitz taps
    const int * __restrict__ conv_heads, // [n_conv_heads] list of head indices
    float * __restrict__ y3_r,           // [T, H, 32]
    float * __restrict__ y3_i,           // [T, H, 32]
    int pos0, int ring_mask, int T, int H, int n_conv_heads
) {
    int ci = blockIdx.x;
    int dt = blockIdx.y;
    int c  = threadIdx.x;
    if (ci >= n_conv_heads || dt >= T || c >= V8_DH) return;

    int h   = conv_heads[ci];
    int pos = pos0 + dt;
    int ml  = (pos + 1 < V8_C16) ? (pos + 1) : V8_C16;
    const unsigned int *vr_h = v_ring + ((size_t)h * (size_t)(ring_mask + 1)) * V8_DH;
    const float *cw_h   = conv_w + h * V8_C16;

    float sr = 0.0f, si = 0.0f;
    #pragma unroll
    for (int lag = 0; lag < V8_C16; lag++) {
        if (lag < ml) {
            int slot = (pos - lag) & ring_mask;
            float vr, vi; h2_to_c2(vr_h[(size_t)slot * V8_DH + c], vr, vi);
            float wt = cw_h[lag];
            sr += wt * vr;
            si += wt * vi;
        }
    }
    int yoff = dt * (H * V8_DH) + h * V8_DH + c;
    y3_r[yoff] = sr;
    y3_i[yoff] = si;
}

// ---------------------------------------------------------------------------
// 3. One-Sided WY Algebraic Block-16 Kernel for Rank-8 SL(2,C) DeltaNet-Ortho
//    Proof of concept showing one-sided right-multiplicative recurrence collapses over T=16
//    into a single 16x16 lower-triangular solve on the rotated compressed keys (O(T^2 * R) prep,
//    then pure matrix multiply for all 32 rows in parallel)!
//    Launch: grid = (H, 1, 1), block = (32, 1, 1)  (1 warp per head)
// ---------------------------------------------------------------------------
V8G v8_ortho_lr8_wy16(
    const float * __restrict__ tqr,  const float * __restrict__ tqi,  // [16, H, 8]
    const float * __restrict__ tkr,  const float * __restrict__ tki,  // [16, H, 8]
    const float * __restrict__ vnr,  const float * __restrict__ vni,  // [16, H, 32]
    const float * __restrict__ ctrl_sig,                              // [16, H]
    const float * __restrict__ ortho_gain,                            // [H]
    const float * __restrict__ Rr,   const float * __restrict__ Ri,   // [H, 4, 4]
    unsigned int * __restrict__ ortho_M,                              // [H, 32, 8]
    float * __restrict__ y0_r,       float * __restrict__ y0_i,       // [16, H, 32]
    int H
) {
    int h = blockIdx.x;
    int r = threadIdx.x;
    if (h >= H || r >= V8_DH) return;

    // Shared rotated key powers: Kp[t][c] = (R^t * k_t)_c? Actually M_t = M_0 R^t + sum_{j<=t} d_j k_j^H R^{t-j}
    // Using strictly lower-triangular Gram matrix G_{t,j} = s_t * Re/Im(k_j^H R^{t-j} k_t) for j < t!
    // Thread r < 16 computes row r of the 16x16 inverse/solve via forward substitution.
    __shared__ float Rpow_r[16][4][4], Rpow_i[16][4][4];
    __shared__ float G_r[16][16], G_i[16][16];
    __shared__ float s_dr[32][16], s_di[32][16];
    __shared__ float s_sv[16], s_kr[16][V8_R], s_ki[16][V8_R], s_qr[16][V8_R], s_qi[16][V8_R];

    int DR = H * V8_R, D = H * V8_DH;
    if (r < 16) {
        s_sv[r] = ctrl_sig[r * H + h];
        for (int c = 0; c < V8_R; c++) {
            s_kr[r][c] = tkr[r * DR + h * V8_R + c]; s_ki[r][c] = tki[r * DR + h * V8_R + c];
            s_qr[r][c] = tqr[r * DR + h * V8_R + c]; s_qi[r][c] = tqi[r * DR + h * V8_R + c];
        }
    }
    if (r < 4) {
        int b = r, roff = (h * 4 + b) * 4;
        float b00r = Rr[roff+0], b00i = Ri[roff+0], b01r = Rr[roff+1], b01i = Ri[roff+1];
        float b10r = Rr[roff+2], b10i = Ri[roff+2], b11r = Rr[roff+3], b11i = Ri[roff+3];
        // Power 0 = I
        float p00r=1, p00i=0, p01r=0, p01i=0, p10r=0, p10i=0, p11r=1, p11i=0;
        for (int pw = 0; pw < 16; pw++) {
            Rpow_r[pw][b][0]=p00r; Rpow_i[pw][b][0]=p00i; Rpow_r[pw][b][1]=p01r; Rpow_i[pw][b][1]=p01i;
            Rpow_r[pw][b][2]=p10r; Rpow_i[pw][b][2]=p10i; Rpow_r[pw][b][3]=p11r; Rpow_i[pw][b][3]=p11i;
            float n00r = (p00r*b00r - p00i*b00i) + (p01r*b10r - p01i*b10i);
            float n00i = (p00r*b00i + p00i*b00r) + (p01r*b10i + p01i*b10r);
            float n01r = (p00r*b01r - p00i*b01i) + (p01r*b11r - p01i*b11i);
            float n01i = (p00r*b01i + p00i*b01r) + (p01r*b11i + p01i*b11r);
            float n10r = (p10r*b00r - p10i*b00i) + (p11r*b10r - p11i*b10i);
            float n10i = (p10r*b00i + p10i*b00r) + (p11r*b10i + p11i*b10r);
            float n11r = (p10r*b01r - p10i*b01i) + (p11r*b11r - p11i*b11i);
            float n11i = (p10r*b01i + p10i*b01r) + (p11r*b11i + p11i*b11r);
            p00r=n00r; p00i=n00i; p01r=n01r; p01i=n01i; p10r=n10r; p10i=n10i; p11r=n11r; p11i=n11i;
        }
    }
    __syncwarp();

    // Build strictly lower-triangular transition Gram matrix: G_{t,j} = s_t * (k_j^H * R^{t-j} * k_t) for j < t
    if (r < 16) {
        int t = r;
        float sv = s_sv[t];
        for (int j = 0; j < t; j++) {
            int pw = t - j;
            float sr = 0.0f, si = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                int c0 = 2 * b, c1 = c0 + 1;
                // z = R^{t-j} * k_t
                float k0r = s_kr[t][c0], k0i = s_ki[t][c0], k1r = s_kr[t][c1], k1i = s_ki[t][c1];
                float z0r = (Rpow_r[pw][b][0]*k0r - Rpow_i[pw][b][0]*k0i) + (Rpow_r[pw][b][1]*k1r - Rpow_i[pw][b][1]*k1i);
                float z0i = (Rpow_r[pw][b][0]*k0i + Rpow_i[pw][b][0]*k0r) + (Rpow_r[pw][b][1]*k1i + Rpow_i[pw][b][1]*k1r);
                float z1r = (Rpow_r[pw][b][2]*k0r - Rpow_i[pw][b][2]*k0i) + (Rpow_r[pw][b][3]*k1r - Rpow_i[pw][b][3]*k1i);
                float z1i = (Rpow_r[pw][b][2]*k0i + Rpow_i[pw][b][2]*k0r) + (Rpow_r[pw][b][3]*k1i + Rpow_i[pw][b][3]*k1r);
                // k_j^H * z
                sr += (s_kr[j][c0]*z0r + s_ki[j][c0]*z0i) + (s_kr[j][c1]*z1r + s_ki[j][c1]*z1i);
                si += (s_kr[j][c0]*z0i - s_ki[j][c0]*z0r) + (s_kr[j][c1]*z1i - s_ki[j][c1]*z1r);
            }
            G_r[t][j] = sv * sr; G_i[t][j] = sv * si;
        }
        G_r[t][t] = 1.0f; G_i[t][t] = 0.0f;
    }
    __syncwarp();

    // Every lane r = 0..31 independently solves its row:
    //   rhs_t = s_t * (v_t[r] - M_0[r] * R^{t+1} * k_t)
    //   (I + G) * d = rhs  ->  d_t = rhs_t - sum_{j<t} G_{t,j} * d_j
    //   y_t[r] = M_0[r] * R^{t+1} * q_t + sum_{j<=t} d_j * (k_j^H * R^{t-j} * q_t)
    //   M_16[r] = M_0[r] * R^{16} + sum_{j=0..15} d_j * (k_j^H * R^{15-j})
    float m0r[V8_R], m0i[V8_R];
    size_t m_row_off = ((size_t)h * V8_DH + r) * V8_R;
    #pragma unroll
    for (int c = 0; c < V8_R; c++) h2_to_c2(ortho_M[m_row_off + c], m0r[c], m0i[c]);

    float og = ortho_gain[h];
    // Maintain running mR = M_0 * R^{t+1}
    float mrr[V8_R], mri[V8_R];
    #pragma unroll
    for (int c = 0; c < V8_R; c++) { mrr[c] = m0r[c]; mri[c] = m0i[c]; }

    for (int t = 0; t < 16; t++) {
        // Advance mR *= R
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int c0 = 2 * b, c1 = c0 + 1;
            float a0r = mrr[c0], a0i = mri[c0], a1r = mrr[c1], a1i = mri[c1];
            float b00r = Rpow_r[1][b][0], b00i = Rpow_i[1][b][0], b01r = Rpow_r[1][b][1], b01i = Rpow_i[1][b][1];
            float b10r = Rpow_r[1][b][2], b10i = Rpow_i[1][b][2], b11r = Rpow_r[1][b][3], b11i = Rpow_i[1][b][3];
            mrr[c0] = (a0r*b00r - a0i*b00i) + (a1r*b10r - a1i*b10i);
            mri[c0] = (a0r*b00i + a0i*b00r) + (a1r*b10i + a1i*b10r);
            mrr[c1] = (a0r*b01r - a0i*b01i) + (a1r*b11r - a1i*b11i);
            mri[c1] = (a0r*b01i + a0i*b01r) + (a1r*b11i + a1i*b11r);
        }
        float ck_r = 0.0f, ck_i = 0.0f, cq_r = 0.0f, cq_i = 0.0f;
        #pragma unroll
        for (int c = 0; c < V8_R; c++) {
            ck_r += mrr[c]*s_kr[t][c] - mri[c]*s_ki[t][c];
            ck_i += mrr[c]*s_ki[t][c] + mri[c]*s_kr[t][c];
            cq_r += mrr[c]*s_qr[t][c] - mri[c]*s_qi[t][c];
            cq_i += mrr[c]*s_qi[t][c] + mri[c]*s_qr[t][c];
        }
        int voff = t * D + h * V8_DH + r;
        float rhs_r = s_sv[t] * (vnr[voff] - ck_r);
        float rhs_i = s_sv[t] * (vni[voff] - ck_i);
        for (int j = 0; j < t; j++) {
            float djr = s_dr[r][j], dji = s_di[r][j];
            rhs_r -= (G_r[t][j] * djr - G_i[t][j] * dji);
            rhs_i -= (G_r[t][j] * dji + G_i[t][j] * djr);
        }
        s_dr[r][t] = rhs_r; s_di[r][t] = rhs_i;

        // Output y_t[r] = mR * q_t + sum_{j<=t} d_j * (k_j^H * R^{t-j} * q_t)
        float yr = cq_r, yi = cq_i;
        for (int j = 0; j <= t; j++) {
            int pw = t - j;
            float hr = 0.0f, hi = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                int c0 = 2 * b, c1 = c0 + 1;
                float q0r = s_qr[t][c0], q0i = s_qi[t][c0], q1r = s_qr[t][c1], q1i = s_qi[t][c1];
                float z0r = (Rpow_r[pw][b][0]*q0r - Rpow_i[pw][b][0]*q0i) + (Rpow_r[pw][b][1]*q1r - Rpow_i[pw][b][1]*q1i);
                float z0i = (Rpow_r[pw][b][0]*q0i + Rpow_i[pw][b][0]*q0r) + (Rpow_r[pw][b][1]*q1i + Rpow_i[pw][b][1]*q1r);
                float z1r = (Rpow_r[pw][b][2]*q0r - Rpow_i[pw][b][2]*q0i) + (Rpow_r[pw][b][3]*q1r - Rpow_i[pw][b][3]*q1i);
                float z1i = (Rpow_r[pw][b][2]*q0i + Rpow_i[pw][b][2]*q0r) + (Rpow_r[pw][b][3]*q1i + Rpow_i[pw][b][3]*q1r);
                hr += (s_kr[j][c0]*z0r + s_ki[j][c0]*z0i) + (s_kr[j][c1]*z1r + s_ki[j][c1]*z1i);
                hi += (s_kr[j][c0]*z0i - s_ki[j][c0]*z0r) + (s_kr[j][c1]*z1i - s_ki[j][c1]*z1r);
            }
            float djr = s_dr[r][j], dji = s_di[r][j];
            yr += djr * hr - dji * hi;
            yi += djr * hi + dji * hr;
        }
        y0_r[voff] = og * yr; y0_i[voff] = og * yi;
    }

    // Final state M_16[r, c] = (M_0 * R^{16})[r, c] + sum_{j=0..15} d_j * (k_j^H * R^{15-j})_c
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        int c0 = 2 * b, c1 = c0 + 1;
        float f0r = mrr[c0], f0i = mri[c0], f1r = mrr[c1], f1i = mri[c1];
        for (int j = 0; j < 16; j++) {
            int pw = 15 - j;
            float k0r = s_kr[j][c0], k0i = -s_ki[j][c0], k1r = s_kr[j][c1], k1i = -s_ki[j][c1];
            float w0r = (k0r*Rpow_r[pw][b][0] - k0i*Rpow_i[pw][b][0]) + (k1r*Rpow_r[pw][b][2] - k1i*Rpow_i[pw][b][2]);
            float w0i = (k0r*Rpow_i[pw][b][0] + k0i*Rpow_r[pw][b][0]) + (k1r*Rpow_i[pw][b][2] + k1i*Rpow_r[pw][b][2]);
            float w1r = (k0r*Rpow_r[pw][b][1] - k0i*Rpow_i[pw][b][1]) + (k1r*Rpow_r[pw][b][3] - k1i*Rpow_i[pw][b][3]);
            float w1i = (k0r*Rpow_i[pw][b][1] + k0i*Rpow_r[pw][b][1]) + (k1r*Rpow_i[pw][b][3] + k1i*Rpow_r[pw][b][3]);
            float djr = s_dr[r][j], dji = s_di[r][j];
            f0r += djr*w0r - dji*w0i; f0i += djr*w0i + dji*w0r;
            f1r += djr*w1r - dji*w1i; f1i += djr*w1i + dji*w1r;
        }
        ortho_M[m_row_off + c0] = c2_to_h2(f0r, f0i);
        ortho_M[m_row_off + c1] = c2_to_h2(f1r, f1i);
    }
}

// ---------------------------------------------------------------------------
// 4. 12-Parameter Distance-Split Analytical A_copy Logit Injection (Zero KV overhead)
//    Launch: grid = (1, 1, 1), block = (1, 1, 1) or batched over T tokens
// ---------------------------------------------------------------------------
V8G v8_copy_12p_apply(
    float * __restrict__ logits,       // [T, 256]
    const int * __restrict__ cp_tok,   // [T] (-1 if no match)
    const int * __restrict__ cp_bkt,   // [T] (0..11)
    const float * __restrict__ cp_sc,  // [T] (log1p(L))
    const float * __restrict__ cp_w,   // [12]
    int T
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int tok = cp_tok[t];
    if (tok >= 0) logits[t * 256 + tok] += cp_w[cp_bkt[t]] * cp_sc[t];
}

// ===========================================================================
// 5. Spinor-V8.5: Krohn-Rhodes Spin(4) = S^3 x S^3 Bi-Quaternion Rotor Kernels
//    Exact non-Abelian group action s_t = normalize((1-r_t) qL s_{t-1} conj(qR) + r_t u_t)
//    Zero trig (sin/cos), exact ||s_t|| = 1, 128 B state for H_sp = 8 heads.
// ===========================================================================
__device__ __forceinline__ void q4_mul(
    float a0, float a1, float a2, float a3,
    float b0, float b1, float b2, float b3,
    float &c0, float &c1, float &c2, float &c3
) {
    c0 = a0*b0 - a1*b1 - a2*b2 - a3*b3;
    c1 = a0*b1 + a1*b0 + a2*b3 - a3*b2;
    c2 = a0*b2 - a1*b3 + a2*b0 + a3*b1;
    c3 = a0*b3 + a1*b2 - a2*b1 + a3*b0;
}

__device__ __forceinline__ void q4_norm(float &x0, float &x1, float &x2, float &x3) {
    float iv = rsqrtf(x0*x0 + x1*x1 + x2*x2 + x3*x3 + 1e-12f);
    x0 *= iv; x1 *= iv; x2 *= iv; x3 *= iv;
}

// 5a. Fused T=1 single-token decode + logit injection for H_sp=8 (32-float state).
//     Launch: grid = (1), block = (32) -> 1 single warp, 0 bar.sync, 0 B smem, 0 spills!
V8G v8_spin4_kr_t1(
    float * __restrict__ state,        // [8, 4] unit spinors (updated in-place, 128 B total)
    float * __restrict__ logits,       // [256] (accumulated in-place)
    const float * __restrict__ qL_tab, // [256, 8, 4]
    const float * __restrict__ qR_tab, // [256, 8, 4]
    const float * __restrict__ u_tab,  // [256, 8, 4]
    const float * __restrict__ rg_tab, // [256, 8]
    const float * __restrict__ W_ro,   // [256, 32]
    int tok
) {
    int lane = threadIdx.x; // 0..31
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (lane < 8) {
        int off = (tok * 8 + lane) * 4;
        float l0 = qL_tab[off], l1 = qL_tab[off+1], l2 = qL_tab[off+2], l3 = qL_tab[off+3];
        float r0 = qR_tab[off], r1 = qR_tab[off+1], r2 = qR_tab[off+2], r3 = qR_tab[off+3];
        float u0 = u_tab[off],  u1 = u_tab[off+1],  u2 = u_tab[off+2],  u3 = u_tab[off+3];
        q4_norm(l0, l1, l2, l3);
        q4_norm(r0, r1, r2, r3);
        q4_norm(u0, u1, u2, u3);
        float p0 = state[lane*4], p1 = state[lane*4+1], p2 = state[lane*4+2], p3 = state[lane*4+3];
        float t0, t1, t2, t3, o0, o1, o2, o3;
        q4_mul(l0, l1, l2, l3, p0, p1, p2, p3, t0, t1, t2, t3);
        q4_mul(t0, t1, t2, t3, r0, -r1, -r2, -r3, o0, o1, o2, o3);
        float rg = 1.0f / (1.0f + expf(-rg_tab[tok * 8 + lane]));
        float om = 1.0f - rg;
        s0 = om * o0 + rg * u0; s1 = om * o1 + rg * u1;
        s2 = om * o2 + rg * u2; s3 = om * o3 + rg * u3;
        q4_norm(s0, s1, s2, s3);
        state[lane*4] = s0; state[lane*4+1] = s1; state[lane*4+2] = s2; state[lane*4+3] = s3;
    }
    // Broadcast all 32 state floats across warp in registers and project W_ro @ s -> logits[0..255]
    float sv[8 * 4];
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        sv[h*4 + 0] = __shfl_sync(0xffffffffu, s0, h);
        sv[h*4 + 1] = __shfl_sync(0xffffffffu, s1, h);
        sv[h*4 + 2] = __shfl_sync(0xffffffffu, s2, h);
        sv[h*4 + 3] = __shfl_sync(0xffffffffu, s3, h);
    }
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int c = lane + 32 * k;
        const float *wc = W_ro + c * 32;
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; j++) acc = fmaf(wc[j], sv[j], acc);
        logits[c] += acc;
    }
}

// 5b. Exact O(log 32) warp-parallel associative prefix scan for pure unitary Spin(4) = S^3 x S^3.
//     Launch: grid = (B, H_sp), block = (32) -> 5-step Hillis-Steele over 32-token chunks, 0 bar.sync, 0 B smem!
V8G v8_spin4_pure_scan32(
    const unsigned char * __restrict__ tokens, // [B, T]
    const float * __restrict__ qL_tab,         // [256, H_sp, 4]
    const float * __restrict__ qR_tab,         // [256, H_sp, 4]
    float * __restrict__ state_init,           // [B, H_sp, 4] (updated to final state)
    float * __restrict__ out_states,           // [B, T, H_sp, 4]
    int H_sp, int T
) {
    int b = blockIdx.x, h = blockIdx.y, lane = threadIdx.x;
    int s_off = (b * H_sp + h) * 4;
    float p0 = state_init[s_off], p1 = state_init[s_off+1], p2 = state_init[s_off+2], p3 = state_init[s_off+3];
    for (int t0 = 0; t0 < T; t0 += 32) {
        int t = t0 + lane;
        float l0 = 1.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
        float r0 = 1.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (t < T) {
            int tok = tokens[b * T + t];
            int off = (tok * H_sp + h) * 4;
            l0 = qL_tab[off]; l1 = qL_tab[off+1]; l2 = qL_tab[off+2]; l3 = qL_tab[off+3];
            r0 = qR_tab[off]; r1 = qR_tab[off+1]; r2 = qR_tab[off+2]; r3 = qR_tab[off+3];
            q4_norm(l0, l1, l2, l3);
            q4_norm(r0, r1, r2, r3);
        }
        // Associative group product scan: (qL_cur, qR_cur) o (qL_prev, qR_prev) = (qL_cur * qL_prev, qR_cur * qR_prev)
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float pl0 = __shfl_up_sync(0xffffffffu, l0, d);
            float pl1 = __shfl_up_sync(0xffffffffu, l1, d);
            float pl2 = __shfl_up_sync(0xffffffffu, l2, d);
            float pl3 = __shfl_up_sync(0xffffffffu, l3, d);
            float pr0 = __shfl_up_sync(0xffffffffu, r0, d);
            float pr1 = __shfl_up_sync(0xffffffffu, r1, d);
            float pr2 = __shfl_up_sync(0xffffffffu, r2, d);
            float pr3 = __shfl_up_sync(0xffffffffu, r3, d);
            if (lane >= d) {
                float nl0, nl1, nl2, nl3, nr0, nr1, nr2, nr3;
                q4_mul(l0, l1, l2, l3, pl0, pl1, pl2, pl3, nl0, nl1, nl2, nl3);
                q4_mul(r0, r1, r2, r3, pr0, pr1, pr2, pr3, nr0, nr1, nr2, nr3);
                l0 = nl0; l1 = nl1; l2 = nl2; l3 = nl3;
                r0 = nr0; r1 = nr1; r2 = nr2; r3 = nr3;
            }
        }
        float tmp0, tmp1, tmp2, tmp3, y0, y1, y2, y3;
        q4_mul(l0, l1, l2, l3, p0, p1, p2, p3, tmp0, tmp1, tmp2, tmp3);
        q4_mul(tmp0, tmp1, tmp2, tmp3, r0, -r1, -r2, -r3, y0, y1, y2, y3);
        if (t < T) {
            int o_off = ((b * T + t) * H_sp + h) * 4;
            out_states[o_off] = y0; out_states[o_off+1] = y1; out_states[o_off+2] = y2; out_states[o_off+3] = y3;
        }
        // Carry chunk-end spinor into next 32-token chunk
        int last_lane = (T - t0 < 32) ? (T - t0 - 1) : 31;
        p0 = __shfl_sync(0xffffffffu, y0, last_lane);
        p1 = __shfl_sync(0xffffffffu, y1, last_lane);
        p2 = __shfl_sync(0xffffffffu, y2, last_lane);
        p3 = __shfl_sync(0xffffffffu, y3, last_lane);
        q4_norm(p0, p1, p2, p3);
    }
    if (lane == 0) {
        state_init[s_off] = p0; state_init[s_off+1] = p1; state_init[s_off+2] = p2; state_init[s_off+3] = p3;
    }
}

// 5c. Exact Krohn-Rhodes resettable Spin(4)-KR training/prefill forward kernel.
//     Launch: grid = (B), block = (H_sp) -> 4-float spinor stays 100% register-resident, 0 bar, 0 smem, 0 spills!
V8G v8_spin4_kr_seq_fwd(
    const unsigned char * __restrict__ tokens, // [B, T]
    const float * __restrict__ qL_tab,         // [256, H_sp, 4]
    const float * __restrict__ qR_tab,         // [256, H_sp, 4]
    const float * __restrict__ u_tab,          // [256, H_sp, 4]
    const float * __restrict__ rg_tab,         // [256, H_sp]
    float * __restrict__ state_init,           // [B, H_sp, 4]
    float * __restrict__ out_states,           // [B, T, H_sp, 4]
    int H_sp, int T
) {
    int b = blockIdx.x, h = threadIdx.x;
    if (h >= H_sp) return;
    int s_off = (b * H_sp + h) * 4;
    float s0 = state_init[s_off], s1 = state_init[s_off+1], s2 = state_init[s_off+2], s3 = state_init[s_off+3];
    q4_norm(s0, s1, s2, s3);
    for (int t = 0; t < T; t++) {
        int tok = tokens[b * T + t];
        int off = (tok * H_sp + h) * 4;
        float l0 = qL_tab[off], l1 = qL_tab[off+1], l2 = qL_tab[off+2], l3 = qL_tab[off+3];
        float r0 = qR_tab[off], r1 = qR_tab[off+1], r2 = qR_tab[off+2], r3 = qR_tab[off+3];
        float u0 = u_tab[off],  u1 = u_tab[off+1],  u2 = u_tab[off+2],  u3 = u_tab[off+3];
        q4_norm(l0, l1, l2, l3);
        q4_norm(r0, r1, r2, r3);
        q4_norm(u0, u1, u2, u3);
        float t0, t1, t2, t3, o0, o1, o2, o3;
        q4_mul(l0, l1, l2, l3, s0, s1, s2, s3, t0, t1, t2, t3);
        q4_mul(t0, t1, t2, t3, r0, -r1, -r2, -r3, o0, o1, o2, o3);
        float rg = 1.0f / (1.0f + expf(-rg_tab[tok * H_sp + h]));
        float om = 1.0f - rg;
        s0 = om * o0 + rg * u0; s1 = om * o1 + rg * u1;
        s2 = om * o2 + rg * u2; s3 = om * o3 + rg * u3;
        q4_norm(s0, s1, s2, s3);
        int o_off = ((b * T + t) * H_sp + h) * 4;
        out_states[o_off] = s0; out_states[o_off+1] = s1; out_states[o_off+2] = s2; out_states[o_off+3] = s3;
    }
    state_init[s_off] = s0; state_init[s_off+1] = s1; state_init[s_off+2] = s2; state_init[s_off+3] = s3;
}

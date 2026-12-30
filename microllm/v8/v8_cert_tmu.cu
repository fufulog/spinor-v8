// Certified Post-Decode Hardware BC5_SNORM Cold-KV Attention + Automatic Dense Fallback.
// Appended to v8_stream.cu when building runs/v8/build/v8_stream_cert.cu (zero changes to stock v8_stream.cu).

VDI void atomic_max_pos_f32(float *addr, float val) {
    unsigned int *uaddr = (unsigned int *)addr;
    unsigned int uval = __float_as_uint(val);
    atomicMax(uaddr, uval);
}

// Compute sum of squared certified scalar upper bounds for row dy in a 4x4 BC4_SNORM 8-val block.
// Uses the exhaustively verified SM 12.0 hardware /43 ramp weights {0,43,6,12,19,24,31,37}/43
// (max |hw - ramp43| = 0.000040771 across all 259,080 [-127..127] 8-val states, 0 violations!).
VDI float bc4_row_cert_n2(unsigned long long blk, int dy, float delta_tmu) {
    int e0 = (int)(signed char)(blk & 0xffULL);
    int e1 = (int)(signed char)((blk >> 8) & 0xffULL);
    float a0 = (e0 == -128) ? -1.0f : ((float)e0 * (1.0f / 127.0f));
    float a1 = (e1 == -128) ? -1.0f : ((float)e1 * (1.0f / 127.0f));
    unsigned long long idx_bits = blk >> 16;
    const float w43[8] = {0.0f, 1.0f, 6.0f/43.0f, 12.0f/43.0f, 19.0f/43.0f, 24.0f/43.0f, 31.0f/43.0f, 37.0f/43.0f};
    float s2 = 0.0f;
    #pragma unroll
    for (int dx = 0; dx < 4; dx++) {
        int t = (dy << 2) | dx;
        int c = (int)((idx_bits >> (3 * t)) & 7ULL);
        float w = w43[c];
        float hv = fmaf(w, a1 - a0, a0);
        float ub = fminf(1.0f, fabsf(hv) + delta_tmu);
        s2 = fmaf(ub, ub, s2);
    }
    return s2;
}

// Certified pack: bit-exact BC5 encoding + certified post-decode K/V row norms B_blk/B_all/V_all.
// Grid=(n_quads, nl), Block=64 (8 heads x 8 channel-groups of 4 complex coords each).
VG v6_cert_pack_4(const VState *s, uint4 *out_k, uint4 *out_v, const VCertTMUDev *cdev, int pos0, int n_quads) {
    int by = blockIdx.x, l = blockIdx.y, bx = threadIdx.x;
    int h = bx >> 3, c_grp = bx & 7, c0 = c_grp << 2, t0 = pos0 + (by << 2);
    int max_tok = cdev->max_tok, n_blk = cdev->n_blk;
    float delta = cdev->delta_tmu;
    const VLayerState &st = s->layer[l];
    float kr[16], ki[16], vr[16], vi[16];
    #pragma unroll
    for (int dy = 0; dy < 4; dy++) {
        int slot = (t0 + dy) % VR;
        #pragma unroll
        for (int dx = 0; dx < 4; dx++) {
            VC k, v;
            vkv6_read(st, h, slot, c0 + dx, k, v);
            int idx = (dy << 2) | dx;
            kr[idx] = k.x; ki[idx] = k.y; vr[idx] = v.x; vi[idx] = v.y;
        }
    }
    unsigned long long kbr = v6_encode_bc4s_16(kr), kbi = v6_encode_bc4s_16(ki);
    unsigned long long vbr = v6_encode_bc4s_16(vr), vbi = v6_encode_bc4s_16(vi);
    size_t boff = ((size_t)l * (size_t)n_quads + (size_t)by) * 64ULL + (size_t)bx;
    out_k[boff] = make_uint4((unsigned)kbr, (unsigned)(kbr >> 32), (unsigned)kbi, (unsigned)(kbi >> 32));
    out_v[boff] = make_uint4((unsigned)vbr, (unsigned)(vbr >> 32), (unsigned)vbi, (unsigned)(vbi >> 32));

    float *B_blk = (float *)cdev->B_blk_dev;
    float *B_all = (float *)cdev->B_all_dev;
    float *V_all = (float *)cdev->V_all_dev;
    int lh = l * VH + h;
    float b_qmax = 0.0f, v_qmax = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 4; dy++) {
        float sk2 = bc4_row_cert_n2(kbr, dy, delta) + bc4_row_cert_n2(kbi, dy, delta);
        float sv2 = bc4_row_cert_n2(vbr, dy, delta) + bc4_row_cert_n2(vbi, dy, delta);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk2 += __shfl_xor_sync(0xffffffffu, sk2, off, 8);
            sv2 += __shfl_xor_sync(0xffffffffu, sv2, off, 8);
        }
        if (c_grp == 0) {
            float b_row = 1.0001f * sqrtf(sk2);
            float v_row = 1.0001f * sqrtf(sv2);
            if (b_row > b_qmax) b_qmax = b_row;
            if (v_row > v_qmax) v_qmax = v_row;
        }
    }
    if (c_grp == 0) {
        int blk = (t0 % max_tok) >> 6; /* all 4 tokens of quad share one 64-tok block */
        atomic_max_pos_f32(&B_blk[(size_t)lh * (size_t)n_blk + (size_t)blk], b_qmax);
        atomic_max_pos_f32(&B_all[lh], b_qmax);
        atomic_max_pos_f32(&V_all[lh], v_qmax);
    }
    if (bx < VH) {
        float *gd = (float *)cdev->G_dev + ((size_t)l * VH + (size_t)bx) * (size_t)max_tok;
        #pragma unroll
        for (int dy = 0; dy < 4; dy++) gd[(t0 + dy) % max_tok] = st.G[bx][(t0 + dy) % VR];
    }
}

// Recompute certified post-decode norm directly from raw packed BC5 uint4 buffers (used for adversarial injection tests!).
// Grid=(1, 1), Block=64 (1 quad for one layer l).
VG v6_cert_recompute_quad_norm(const uint4 *blk_k, const uint4 *blk_v, const VCertTMUDev *cdev, int l, int t0) {
    int bx = threadIdx.x, h = bx >> 3, c_grp = bx & 7;
    int max_tok = cdev->max_tok, n_blk = cdev->n_blk;
    float delta = cdev->delta_tmu;
    uint4 kb = blk_k[bx], vb = blk_v[bx];
    unsigned long long kbr = (unsigned long long)kb.x | ((unsigned long long)kb.y << 32);
    unsigned long long kbi = (unsigned long long)kb.z | ((unsigned long long)kb.w << 32);
    unsigned long long vbr = (unsigned long long)vb.x | ((unsigned long long)vb.y << 32);
    unsigned long long vbi = (unsigned long long)vb.z | ((unsigned long long)vb.w << 32);
    float *B_blk = (float *)cdev->B_blk_dev;
    float *B_all = (float *)cdev->B_all_dev;
    float *V_all = (float *)cdev->V_all_dev;
    int lh = l * VH + h;
    float b_qmax = 0.0f, v_qmax = 0.0f;
    #pragma unroll
    for (int dy = 0; dy < 4; dy++) {
        float sk2 = bc4_row_cert_n2(kbr, dy, delta) + bc4_row_cert_n2(kbi, dy, delta);
        float sv2 = bc4_row_cert_n2(vbr, dy, delta) + bc4_row_cert_n2(vbi, dy, delta);
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sk2 += __shfl_xor_sync(0xffffffffu, sk2, off, 8);
            sv2 += __shfl_xor_sync(0xffffffffu, sv2, off, 8);
        }
        if (c_grp == 0) {
            float b_row = 1.0001f * sqrtf(sk2);
            float v_row = 1.0001f * sqrtf(sv2);
            if (b_row > b_qmax) b_qmax = b_row;
            if (v_row > v_qmax) v_qmax = v_row;
        }
    }
    if (c_grp == 0) {
        int blk = (t0 % max_tok) >> 6;
        atomic_max_pos_f32(&B_blk[(size_t)lh * (size_t)n_blk + (size_t)blk], b_qmax);
        atomic_max_pos_f32(&B_all[lh], b_qmax);
        atomic_max_pos_f32(&V_all[lh], v_qmax);
    }
}

// Update prefix max B_pref[lh][b] = max_{0..b} B_blk[lh][u] for b in [blk_lo..blk_hi].
// Grid=(1, nl), Block=VH (8 threads per layer).
VG v6_cert_update_pref(const VCertTMUDev *cdev, int blk_lo, int blk_hi) {
    int l = blockIdx.y, h = threadIdx.x;
    if (h >= VH) return;
    int lh = l * VH + h, n_blk = cdev->n_blk;
    const float *B_blk = (const float *)cdev->B_blk_dev + (size_t)lh * (size_t)n_blk;
    float *B_pref = (float *)cdev->B_pref_dev + (size_t)lh * (size_t)n_blk;
    float run = (blk_lo > 0) ? B_pref[blk_lo - 1] : 0.0f;
    for (int b = blk_lo; b <= blk_hi; b++) {
        run = fmaxf(run, B_blk[b]);
        B_pref[b] = run;
    }
}

// Unified Certified & Ablation Cold-KV BC5_SNORM Attention Kernel (T=1, 4-row-per-warp).
// mode:
//   0 = Dense BC5 (exact ground truth)
//   1 = Lazy-V Only (heuristic -18.0f, no break)
//   2 = Break Only (heuristic 1.10, no Lazy-V)
//   3 = Approx Both (stock heuristic 1.10 + -18.0f)
//   4 = Static Analytical Certified (B = 1.436 + 8*delta, hot-seeded, exact mass + fallback)
//   5 = Certified Post-Decode BC5 (OURS: B_pref + hot-seeded + exact mass + fallback)
//   6 = Certified Post-Decode BC5 (NO hot seed ablation: B_pref + cold-only + exact mass + fallback)
VG v6_cert_attn_t1(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *tmu, int l, int T) {
    const int h = blockIdx.x / VTMU_SPLITS, sp = blockIdx.x % VTMU_SPLITS;
    const int tid = threadIdx.x, warp = tid >> 5, c = tid & 31, group = tid >> 3, row = c >> 3, lane = c & 7;
    const int pos = s->pos, hi = pos - VW, lo = max(0, pos - tmu->horizon + 1);
    float *cert_w = (float *)tmu->cert_w_dev;
    float *cert_m = (float *)tmu->cert_m_dev;
    if (hi < lo) {
        if (warp == 0) {
            if (c == 0) {
                b->maxs[0][h][VS + sp] = -1e30f;
                b->den[0][h][VS + sp] = 0.0f;
                cert_w[h * VTMU_SPLITS + sp] = 0.0f;
                cert_m[h * VTMU_SPLITS + sp] = -1e30f;
            }
            b->agg[0][h][VS + sp][c] = zero6();
        }
        return;
    }

    const cudaTextureObject_t texK = (cudaTextureObject_t)tmu->texK[l];
    const cudaTextureObject_t texV = (cudaTextureObject_t)tmu->texV[l];
    const int cap = tmu->max_tok, mask = cap - 1, mode = tmu->mode, count_stats = tmu->count_stats;
    const int lh = l * VH + h, n_blk = tmu->n_blk;
    const float *G = (const float *)tmu->G_dev + (size_t)lh * (size_t)cap;
    const float *B_pref = (const float *)tmu->B_pref_dev + (size_t)lh * (size_t)n_blk;
    const float B_all = ((const float *)tmu->B_all_dev)[lh];
    const float V_all = ((const float *)tmu->V_all_dev)[lh];
    const float beta = w->layer[l].beta[h], abeta = fabsf(beta);
    const float now = s->layer[l].G[h][pos % VR];

    VC q[4], a[4];
    float q2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i] = mload(b->rotq[0][h * 32 + i * 8 + lane]);
        a[i] = zero6();
        q2 += norm6(q[i]);
    }
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off, 8);
    const float q_norm = 1.0001f * sqrtf(q2);

    /* Hot-ring exact (M0, Z0) already computed by v6_local_t1 (includes vacuum sink!). */
    float M0 = -1e30f, Z0 = 0.0f;
    if (mode == 4 || mode == 5) {
        #pragma unroll
        for (int i = 0; i < VS; i++) M0 = fmaxf(M0, b->maxs[0][h][i]);
        #pragma unroll
        for (int i = 0; i < VS; i++) {
            float mi = b->maxs[0][h][i];
            if (mi > -1e29f) Z0 = fmaf(b->den[0][h][i], expf(mi - M0), Z0);
        }
    }

    const int is_cert = (mode >= 4);
    const float eps_mass = 0.90f * tmu->eps;
    const float Vmax = (mode == 4) ? (1.436f + 8.0f * 0.0266122f + 0.01f) : fmaxf(1.01f, V_all);
    const float B_static = 1.436f + 8.0f * 0.0266122f + 1e-4f; /* Sound SM120 /7 static UB = 1.6490 */
    const float bud_coeff = (1.0f / 64.0f) * eps_mass / fmaxf(2.0f * Vmax - eps_mass, 1e-6f);
    const float ub_heur = 1.10f * abeta;

    float pk = (mode == 4 || mode == 5) ? M0 : -1e30f;
    float w_disc = 0.0f;
    float m = -1e30f, den = 0.0f;
    unsigned long long k_rd = 0, k_sk = 0, v_rd = 0, v_sk = 0;
    const int q_lo = lo >> 2, q_hi = hi >> 2;
    const int stride = 8 * VTMU_SPLITS;

    for (int z = q_hi - (sp * 8 + warp); z >= q_lo; z -= stride) {
        int j0 = z << 2, top = min(j0 + 3, hi);
        if (is_cert) {
            if (pk > -1e29f) {
                /* Fast register check with B_all first (0 extra DRAM reads); fall back to tighter B_pref[blk] only if needed! */
                float g_top = G[top & mask];
                float B_unr = (mode == 4) ? B_static : B_all;
                float U_z = abeta * q_norm * B_unr - (now - g_top) + 1e-4f;
                int n_rem_q = (z - q_lo) / stride + 1;
                float n_rem_tok = (float)(n_rem_q << 2);
                float z_lb = (mode == 6) ? 1.0f : (Z0 * expf(M0 - pk) + (pk > M0 ? 1.0f : 0.0f));
                float w_bud = bud_coeff * z_lb;
                float diff = U_z - pk;
                float W_tail = (diff < 60.0f) ? (1.001f * n_rem_tok * expf(diff) + 1e-30f) : 1e30f;
                if (w_disc + W_tail > w_bud && mode != 4 && !tmu->wrapped && (B_all - 1.0f) * abeta * q_norm > 0.5f) {
                    float B_p = B_pref[(top & mask) >> 6];
                    if (B_p < B_all) {
                        U_z = abeta * q_norm * B_p - (now - g_top) + 1e-4f;
                        diff = U_z - pk;
                        W_tail = (diff < 60.0f) ? (1.001f * n_rem_tok * expf(diff) + 1e-30f) : 1e30f;
                    }
                }
                if (w_disc + W_tail <= w_bud) {
                    w_disc += W_tail;
                    if (count_stats && c == 0) {
                        /* Count exact valid tokens skipped in remaining stride */
                        unsigned long long sk = (unsigned long long)(n_rem_q << 2);
                        /* Adjust partial hi/lo endpoints */
                        if (j0 + 3 > hi) sk -= (unsigned long long)(j0 + 3 - hi);
                        int z_last = z - (n_rem_q - 1) * stride;
                        int j_last = z_last << 2;
                        if (j_last < lo) sk -= (unsigned long long)(lo - j_last);
                        k_sk += sk;
                        v_sk += sk;
                    }
                    break;
                }
            }
        } else if (mode == 2 || mode == 3) {
            if (pk > -1e29f && (ub_heur - (now - G[top & mask])) < (pk - 18.0f)) {
                if (count_stats && c == 0) {
                    int n_rem_q = (z - q_lo) / stride + 1;
                    unsigned long long sk = (unsigned long long)(n_rem_q << 2);
                    if (j0 + 3 > hi) sk -= (unsigned long long)(j0 + 3 - hi);
                    int z_last = z - (n_rem_q - 1) * stride;
                    int j_last = z_last << 2;
                    if (j_last < lo) sk -= (unsigned long long)(lo - j_last);
                    k_sk += sk;
                    v_sk += sk;
                }
                break;
            }
        }

        int j = j0 + 3 - row, at = j & mask;
        float fy = (float)at + 0.5f;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float4 kv = tex2D<float4>(texK, (float)(h * 32 + i * 8 + lane) + 0.5f, fy);
            sum += dot6(q[i], make_float2(kv.x, kv.y));
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 8);
        int valid = (j >= lo && j <= hi);
        float score = valid ? (beta * sum - (now - G[at])) : -1e30f;

        int keep = 0;
        if (is_cert) {
            float qmax = score;
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 8));
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 16));
            float pk_new = fmaxf(pk, qmax);
            if (pk_new > pk) {
                w_disc = (pk > -1e29f) ? (w_disc * expf(pk - pk_new)) : 0.0f;
                pk = pk_new;
            }
            float w_row = valid ? (1.001f * expf(score - pk)) : 0.0f;
            float z_lb = (mode == 6) ? (pk > -1e29f ? 1.0f : 0.0f) : (Z0 * expf(M0 - pk) + (pk > M0 ? 1.0f : 0.0f));
            float w_bud = bud_coeff * z_lb;
            float rem_bud = fmaxf(0.0f, 0.5f * w_bud - w_disc);
            int try_skip = (valid && score < pk && w_row <= 0.25f * rem_bud);
            float skip_w = try_skip ? w_row : 0.0f;
            skip_w += __shfl_xor_sync(0xffffffffu, skip_w, 8);
            skip_w += __shfl_xor_sync(0xffffffffu, skip_w, 16);
            w_disc += skip_w;
            keep = (valid && !try_skip);
        } else {
            float u = fmaxf(pk, score);
            u = fmaxf(u, __shfl_up_sync(0xffffffffu, u, 8));
            u = fmaxf(u, __shfl_up_sync(0xffffffffu, u, 16));
            float before = __shfl_up_sync(0xffffffffu, u, 8);
            if (row == 0) before = pk;
            pk = __shfl_sync(0xffffffffu, u, 31);
            int use_lazy = (mode == 1 || mode == 3);
            keep = valid && (!use_lazy || score > before - 18.0f);
        }

        if (count_stats && lane == 0 && valid) {
            k_rd += 1;
            if (keep) v_rd += 1; else v_sk += 1;
        }
        if (keep) {
            float nm = fmaxf(m, score);
            float eo = (m > -1e29f) ? __expf(m - nm) : 0.0f;
            float en = __expf(score - nm);
            den = fmaf(den, eo, en);
            m = nm;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 vv = tex2D<float4>(texV, (float)(h * 32 + i * 8 + lane) + 0.5f, fy);
                a[i] = mplus(mscale(a[i], eo), mscale(make_float2(vv.x, vv.y), en));
            }
        }
    }

    if (count_stats && lane == 0) {
        unsigned long long *cnt = (unsigned long long *)tmu->counters_dev;
        if (k_rd) atomicAdd(&cnt[0], k_rd);
        if (k_sk) atomicAdd(&cnt[1], k_sk);
        if (v_rd) atomicAdd(&cnt[2], v_rd);
        if (v_sk) atomicAdd(&cnt[3], v_sk);
    }

    __shared__ float mx[32], dn[32], wp[8], wd[8], w_pk[8], w_dw[8];
    __shared__ VC tmp[32][33], wa[8][33];
    #pragma unroll
    for (int i = 0; i < 4; i++) tmp[group][i * 8 + lane] = a[i];
    if (!lane) { mx[group] = m; dn[group] = den; }
    __syncthreads();

    float rp = -1e30f;
    #pragma unroll
    for (int i = 0; i < 4; i++) rp = fmaxf(rp, mx[warp * 4 + i]);
    float ps = 0.0f;
    VC vs = zero6();
    if (rp > -1e29f) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int g = warp * 4 + i;
            if (mx[g] > -1e29f) {
                float t = __expf(mx[g] - rp);
                ps = fmaf(t, dn[g], ps);
                vs = mplus(vs, mscale(tmp[g][c], t));
            }
        }
    }
    if (!c) {
        wp[warp] = rp; wd[warp] = ps;
        w_pk[warp] = pk; w_dw[warp] = w_disc;
    }
    wa[warp][c] = vs;
    __syncthreads();

    if (!warp) {
        float fp = wp[0], fd = 0.0f;
        #pragma unroll
        for (int j = 1; j < 8; j++) fp = fmaxf(fp, wp[j]);
        VC v = zero6();
        if (fp > -1e29f) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (wp[j] > -1e29f) {
                    float z = __expf(wp[j] - fp);
                    fd = fmaf(z, wd[j], fd);
                    v = mplus(v, mscale(wa[j][c], z));
                }
            }
        }
        if (c == 0) {
            b->maxs[0][h][VS + sp] = fp;
            b->den[0][h][VS + sp] = fd;
            float cm = -1e30f, cw = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++) if (w_dw[j] > 0.0f) cm = fmaxf(cm, w_pk[j]);
            if (cm > -1e29f) {
                #pragma unroll
                for (int j = 0; j < 8; j++) if (w_dw[j] > 0.0f) cw += w_dw[j] * expf(w_pk[j] - cm);
            }
            cert_m[h * VTMU_SPLITS + sp] = cm;
            cert_w[h * VTMU_SPLITS + sp] = cw;
        }
        b->agg[0][h][VS + sp][c] = v;
    }
}

// Post-reduction global head certificate verifier: sets fb_mask[h]=1 iff certified L2 error UB > eps.
// Grid=(1, 1), Block=VH (8 threads).
VG v6_cert_check_and_flag(const VBuf *b, const VCertTMUDev *tmu, int l) {
    int h = threadIdx.x;
    if (h >= VH) return;
    const float *cert_w = (const float *)tmu->cert_w_dev;
    const float *cert_m = (const float *)tmu->cert_m_dev;
    int *fb = (int *)tmu->fb_mask_dev;
    float *err_out = (float *)tmu->err_ub_dev;
    int lh = l * VH + h;
    float V_all = ((const float *)tmu->V_all_dev)[lh];
    float Vmax = (tmu->mode == 4) ? (1.436f + 8.0f * 0.0266122f + 0.01f) : fmaxf(1.01f, V_all);

    float M_all = -1e30f, Z_all = 0.0f, W_all = 0.0f;
    #pragma unroll
    for (int i = 0; i < VS_TOT; i++) M_all = fmaxf(M_all, b->maxs[0][h][i]);
    #pragma unroll
    for (int i = 0; i < VS_TOT; i++) {
        float mi = b->maxs[0][h][i];
        if (mi > -1e29f) Z_all = fmaf(b->den[0][h][i], expf(mi - M_all), Z_all);
    }
    #pragma unroll
    for (int sp = 0; sp < VTMU_SPLITS; sp++) {
        float cw = cert_w[h * VTMU_SPLITS + sp];
        float cm = cert_m[h * VTMU_SPLITS + sp];
        if (cw > 0.0f && cm > -1e29f) {
            float df = cm - M_all;
            W_all += (df < 60.0f) ? (cw * expf(df)) : 1e30f;
        }
    }
    float err_ub = (Z_all + W_all > 0.0f) ? ((2.0f * Vmax * W_all) / (Z_all + W_all)) : 1e30f;
    int need_fb = (!(err_ub <= tmu->eps) || !isfinite(err_ub)) ? 1 : 0;
    fb[h] = need_fb;
    err_out[h] = err_ub;
    if (tmu->count_stats) {
        unsigned long long *cnt = (unsigned long long *)tmu->counters_dev;
        atomicAdd(&cnt[5], 1ULL);
        if (need_fb) atomicAdd(&cnt[4], 1ULL);
    }
}

// Zero-host-sync automatic exact dense BC5 fallback for any head flagged by fb_mask[h].
// Grid=(VH * VTMU_SPLITS, 1), Block=256.
VG v6_cert_fallback_dense(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *tmu, int l, int T) {
    const int h = blockIdx.x / VTMU_SPLITS, sp = blockIdx.x % VTMU_SPLITS;
    if (!((const int *)tmu->fb_mask_dev)[h]) return;
    const int tid = threadIdx.x, warp = tid >> 5, c = tid & 31, group = tid >> 3, row = c >> 3, lane = c & 7;
    const int pos = s->pos, hi = pos - VW, lo = max(0, pos - tmu->horizon + 1);
    if (hi < lo) return;
    const cudaTextureObject_t texK = (cudaTextureObject_t)tmu->texK[l];
    const cudaTextureObject_t texV = (cudaTextureObject_t)tmu->texV[l];
    const int cap = tmu->max_tok, mask = cap - 1;
    const float *G = (const float *)tmu->G_dev + ((size_t)l * VH + (size_t)h) * (size_t)cap;
    const float beta = w->layer[l].beta[h], now = s->layer[l].G[h][pos % VR];
    VC q[4], a[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i] = mload(b->rotq[0][h * 32 + i * 8 + lane]);
        a[i] = zero6();
    }
    float m = -1e30f, den = 0.0f;
    for (int z = (hi >> 2) - (sp * 8 + warp); z >= (lo >> 2); z -= 8 * VTMU_SPLITS) {
        int j0 = z << 2, j = j0 + 3 - row, at = j & mask;
        float fy = (float)at + 0.5f;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float4 kv = tex2D<float4>(texK, (float)(h * 32 + i * 8 + lane) + 0.5f, fy);
            sum += dot6(q[i], make_float2(kv.x, kv.y));
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 8);
        if (j >= lo && j <= hi) {
            float score = beta * sum - (now - G[at]);
            float nm = fmaxf(m, score);
            float eo = (m > -1e29f) ? __expf(m - nm) : 0.0f;
            float en = __expf(score - nm);
            den = fmaf(den, eo, en);
            m = nm;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 vv = tex2D<float4>(texV, (float)(h * 32 + i * 8 + lane) + 0.5f, fy);
                a[i] = mplus(mscale(a[i], eo), mscale(make_float2(vv.x, vv.y), en));
            }
        }
    }
    __shared__ float mx[32], dn[32], wp[8], wd[8];
    __shared__ VC tmp[32][33], wa[8][33];
    #pragma unroll
    for (int i = 0; i < 4; i++) tmp[group][i * 8 + lane] = a[i];
    if (!lane) { mx[group] = m; dn[group] = den; }
    __syncthreads();
    float rp = -1e30f;
    #pragma unroll
    for (int i = 0; i < 4; i++) rp = fmaxf(rp, mx[warp * 4 + i]);
    float ps = 0.0f;
    VC vs = zero6();
    if (rp > -1e29f) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int g = warp * 4 + i;
            if (mx[g] > -1e29f) {
                float t = __expf(mx[g] - rp);
                ps = fmaf(t, dn[g], ps);
                vs = mplus(vs, mscale(tmp[g][c], t));
            }
        }
    }
    if (!c) { wp[warp] = rp; wd[warp] = ps; }
    wa[warp][c] = vs;
    __syncthreads();
    if (!warp) {
        float fp = wp[0], fd = 0.0f;
        #pragma unroll
        for (int j = 1; j < 8; j++) fp = fmaxf(fp, wp[j]);
        VC v = zero6();
        if (fp > -1e29f) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (wp[j] > -1e29f) {
                    float z = __expf(wp[j] - fp);
                    fd = fmaf(z, wd[j], fd);
                    v = mplus(v, mscale(wa[j][c], z));
                }
            }
        }
        if (c == 0) { b->maxs[0][h][VS + sp] = fp; b->den[0][h][VS + sp] = fd; }
        b->agg[0][h][VS + sp][c] = v;
    }
}

// Verification helper (NOT in timed decode): extract exact per-head normalized attention output y_h (VH x 64 floats).
// Grid=(VH, 1), Block=32.
VG v6_cert_extract_head_y(const VBuf *b, float *out_y) {
    int h = blockIdx.x, c = threadIdx.x;
    float peak = -1e30f, den = 0.0f;
    VC y = zero6();
    #pragma unroll
    for (int i = 0; i < VS_TOT; i++) peak = fmaxf(peak, b->maxs[0][h][i]);
    #pragma unroll
    for (int i = 0; i < VS_TOT; i++) {
        float mi = b->maxs[0][h][i];
        if (mi > -1e29f) {
            float v = __expf(mi - peak);
            y = mplus(y, mscale(b->agg[0][h][i][c], v));
            den = fmaf(v, b->den[0][h][i], den);
        }
    }
    float inv = (den > 0.0f) ? (1.0f / den) : 0.0f;
    out_y[h * 64 + c * 2 + 0] = y.x * inv;
    out_y[h * 64 + c * 2 + 1] = y.y * inv;
}

// ============================================================================
// SPECIALIZED ZERO-OVERHEAD TIMED KERNELS (no count_stats / no mode branches!)
// Ensures apples-to-apples register pressure for Dense BC5 vs Approx vs CertOurs!
// ============================================================================
template<int MODE>
__device__ __forceinline__ void v6_cert_timed_impl(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *tmu, int l) {
    const int h = blockIdx.x / VTMU_SPLITS, sp = blockIdx.x % VTMU_SPLITS;
    const int tid = threadIdx.x, warp = tid >> 5, c = tid & 31, group = tid >> 3, row = c >> 3, lane = c & 7;
    const int pos = s->pos, hi = pos - VW, lo = max(0, pos - tmu->horizon + 1);
    float *cert_w = (float *)tmu->cert_w_dev;
    float *cert_m = (float *)tmu->cert_m_dev;
    if (hi < lo) {
        if (warp == 0) {
            if (c == 0) {
                b->maxs[0][h][VS + sp] = -1e30f;
                b->den[0][h][VS + sp] = 0.0f;
                if (MODE >= 4) { cert_w[h * VTMU_SPLITS + sp] = 0.0f; cert_m[h * VTMU_SPLITS + sp] = -1e30f; }
            }
            b->agg[0][h][VS + sp][c] = zero6();
        }
        return;
    }
    const cudaTextureObject_t texK = (cudaTextureObject_t)tmu->texK[l];
    const cudaTextureObject_t texV = (cudaTextureObject_t)tmu->texV[l];
    const int cap = tmu->max_tok, mask = cap - 1;
    const int lh = l * VH + h, n_blk = tmu->n_blk;
    const float *G = (const float *)tmu->G_dev + (size_t)lh * (size_t)cap;
    const float beta = w->layer[l].beta[h], abeta = fabsf(beta);
    const float now = s->layer[l].G[h][pos % VR];
    VC q[4], a[4];
    float q2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        q[i] = mload(b->rotq[0][h * 32 + i * 8 + lane]);
        a[i] = zero6();
        if (MODE >= 4) q2 += norm6(q[i]);
    }
    float q_norm = 0.0f, M0 = -1e30f, Z0 = 0.0f, B_all = 0.0f, bud_coeff = 0.0f;
    const float *B_pref = NULL;
    if (MODE >= 4) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) q2 += __shfl_xor_sync(0xffffffffu, q2, off, 8);
        q_norm = 1.0001f * sqrtf(q2);
        if (MODE == 4 || MODE == 5) {
            #pragma unroll
            for (int i = 0; i < VS; i++) M0 = fmaxf(M0, b->maxs[0][h][i]);
            #pragma unroll
            for (int i = 0; i < VS; i++) {
                float mi = b->maxs[0][h][i];
                if (mi > -1e29f) Z0 = fmaf(b->den[0][h][i], expf(mi - M0), Z0);
            }
        }
        B_pref = (const float *)tmu->B_pref_dev + (size_t)lh * (size_t)n_blk;
        B_all = (MODE == 4) ? (1.436f + 8.0f * 0.0266122f + 1e-4f) : ((const float *)tmu->B_all_dev)[lh];
        float Vmax = (MODE == 4) ? (1.436f + 8.0f * 0.0266122f + 0.01f) : fmaxf(1.01f, ((const float *)tmu->V_all_dev)[lh]);
        float eps_mass = 0.90f * tmu->eps;
        bud_coeff = (1.0f / 64.0f) * eps_mass / fmaxf(2.0f * Vmax - eps_mass, 1e-6f);
    }
    const float ub_heur = 1.10f * abeta;
    float pk = (MODE == 4 || MODE == 5) ? M0 : -1e30f;
    float w_disc = 0.0f, m = -1e30f, den = 0.0f;
    const int q_lo = lo >> 2, q_hi = hi >> 2, stride = 8 * VTMU_SPLITS;
    for (int z = q_hi - (sp * 8 + warp); z >= q_lo; z -= stride) {
        int j0 = z << 2, top = min(j0 + 3, hi);
        if (MODE >= 4) {
            if (pk > -1e29f) {
                float g_top = G[top & mask];
                float U_z = abeta * q_norm * B_all - (now - g_top) + 1e-4f;
                int n_rem_q = (z - q_lo) / stride + 1;
                float n_rem_tok = (float)(n_rem_q << 2);
                float z_lb = (MODE == 6) ? 1.0f : (Z0 * expf(M0 - pk) + (pk > M0 ? 1.0f : 0.0f));
                float w_bud = bud_coeff * z_lb;
                float diff = U_z - pk;
                float W_tail = (diff < 60.0f) ? (1.001f * n_rem_tok * expf(diff) + 1e-30f) : 1e30f;
                if (MODE != 4 && w_disc + W_tail > w_bud && !tmu->wrapped && (B_all - 1.0f) * abeta * q_norm > 0.5f) {
                    float B_p = B_pref[(top & mask) >> 6];
                    if (B_p < B_all) {
                        U_z = abeta * q_norm * B_p - (now - g_top) + 1e-4f;
                        diff = U_z - pk;
                        W_tail = (diff < 60.0f) ? (1.001f * n_rem_tok * expf(diff) + 1e-30f) : 1e30f;
                    }
                }
                if (w_disc + W_tail <= w_bud) { w_disc += W_tail; break; }
            }
        } else if (MODE == 2 || MODE == 3) {
            if (pk > -1e29f && (ub_heur - (now - G[top & mask])) < (pk - 18.0f)) break;
        }
        int j = j0 + 3 - row, at = j & mask;
        float fy = (float)at + 0.5f;
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            float4 kv = tex2D<float4>(texK, (float)(h * 32 + i * 8 + lane) + 0.5f, fy);
            sum += dot6(q[i], make_float2(kv.x, kv.y));
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off, 8);
        int valid = (j >= lo && j <= hi);
        float score = valid ? (beta * sum - (now - G[at])) : -1e30f;
        int keep;
        if (MODE == 0) {
            keep = valid;
        } else if (MODE >= 4) {
            float qmax = score;
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 8));
            qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, 16));
            float pk_new = fmaxf(pk, qmax);
            if (pk_new > pk) {
                w_disc = (pk > -1e29f) ? (w_disc * expf(pk - pk_new)) : 0.0f;
                pk = pk_new;
            }
            float w_row = valid ? (1.001f * expf(score - pk)) : 0.0f;
            float z_lb = (MODE == 6) ? (pk > -1e29f ? 1.0f : 0.0f) : (Z0 * expf(M0 - pk) + (pk > M0 ? 1.0f : 0.0f));
            float w_bud = bud_coeff * z_lb;
            float rem_bud = fmaxf(0.0f, 0.5f * w_bud - w_disc);
            int try_skip = (valid && score < pk && w_row <= 0.25f * rem_bud);
            float skip_w = try_skip ? w_row : 0.0f;
            skip_w += __shfl_xor_sync(0xffffffffu, skip_w, 8);
            skip_w += __shfl_xor_sync(0xffffffffu, skip_w, 16);
            w_disc += skip_w;
            keep = (valid && !try_skip);
        } else {
            float u = fmaxf(pk, score);
            u = fmaxf(u, __shfl_up_sync(0xffffffffu, u, 8));
            u = fmaxf(u, __shfl_up_sync(0xffffffffu, u, 16));
            float before = __shfl_up_sync(0xffffffffu, u, 8);
            if (row == 0) before = pk;
            pk = __shfl_sync(0xffffffffu, u, 31);
            keep = (MODE == 2) ? valid : (valid && score > before - 18.0f);
        }
        if (keep) {
            float nm = fmaxf(m, score);
            float eo = (m > -1e29f) ? __expf(m - nm) : 0.0f;
            float en = __expf(score - nm);
            den = fmaf(den, eo, en);
            m = nm;
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                float4 vv = tex2D<float4>(texV, (float)(h * 32 + i * 8 + lane) + 0.5f, fy);
                a[i] = mplus(mscale(a[i], eo), mscale(make_float2(vv.x, vv.y), en));
            }
        }
    }
    __shared__ float mx[32], dn[32], wp[8], wd[8], w_pk[8], w_dw[8];
    __shared__ VC tmp[32][33], wa[8][33];
    #pragma unroll
    for (int i = 0; i < 4; i++) tmp[group][i * 8 + lane] = a[i];
    if (!lane) { mx[group] = m; dn[group] = den; }
    __syncthreads();
    float rp = -1e30f;
    #pragma unroll
    for (int i = 0; i < 4; i++) rp = fmaxf(rp, mx[warp * 4 + i]);
    float ps = 0.0f;
    VC vs = zero6();
    if (rp > -1e29f) {
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            int g = warp * 4 + i;
            if (mx[g] > -1e29f) {
                float t = __expf(mx[g] - rp);
                ps = fmaf(t, dn[g], ps);
                vs = mplus(vs, mscale(tmp[g][c], t));
            }
        }
    }
    if (!c) { wp[warp] = rp; wd[warp] = ps; if (MODE >= 4) { w_pk[warp] = pk; w_dw[warp] = w_disc; } }
    wa[warp][c] = vs;
    __syncthreads();
    if (!warp) {
        float fp = wp[0], fd = 0.0f;
        #pragma unroll
        for (int j = 1; j < 8; j++) fp = fmaxf(fp, wp[j]);
        VC v = zero6();
        if (fp > -1e29f) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (wp[j] > -1e29f) {
                    float z = __expf(wp[j] - fp);
                    fd = fmaf(z, wd[j], fd);
                    v = mplus(v, mscale(wa[j][c], z));
                }
            }
        }
        if (c == 0) {
            b->maxs[0][h][VS + sp] = fp;
            b->den[0][h][VS + sp] = fd;
            if (MODE >= 4) {
                float cm = -1e30f, cw = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; j++) if (w_dw[j] > 0.0f) cm = fmaxf(cm, w_pk[j]);
                if (cm > -1e29f) {
                    #pragma unroll
                    for (int j = 0; j < 8; j++) if (w_dw[j] > 0.0f) cw += w_dw[j] * expf(w_pk[j] - cm);
                }
                cert_m[h * VTMU_SPLITS + sp] = cm;
                cert_w[h * VTMU_SPLITS + sp] = cw;
            }
        }
        b->agg[0][h][VS + sp][c] = v;
    }
}
VG v6_cert_timed_m0(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<0>(w, s, b, t, l); }
VG v6_cert_timed_m1(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<1>(w, s, b, t, l); }
VG v6_cert_timed_m2(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<2>(w, s, b, t, l); }
VG v6_cert_timed_m3(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<3>(w, s, b, t, l); }
VG v6_cert_timed_m4(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<4>(w, s, b, t, l); }
VG v6_cert_timed_m5(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<5>(w, s, b, t, l); }
VG v6_cert_timed_m6(const VWeights *w, const VState *s, VBuf *b, const VCertTMUDev *t, int l, int T) { v6_cert_timed_impl<6>(w, s, b, t, l); }

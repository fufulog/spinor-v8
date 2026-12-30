/* =========================================================================
   Exact O(1) Streaming Spinor Engine + Tier-A Persistent State Snapshots
   (`M_repo`, `K_repo`, `ema_repo`, `conv_repo`, `loc_ring_repo`)
   ========================================================================= */
#ifndef SPINOR_STREAM_H
#define SPINOR_STREAM_H

#define STREAM_STATE_MAGIC 0x53545231u /* "STR1" */
#define STREAM_LOC_W 256

typedef struct {
    CUmodule mod;
    CUfunction cx_conv8_stream;
    CUfunction loxo_ortho_r32_stream;
    CUfunction cx_boltz_ema32_stream;
    CUfunction holo_cayley_dyn64_stream;
    CUfunction cx_loc_boltz32_stream;
    int loaded;
} StreamKernels;

static StreamKernels SK;

static void stream_kernels_load(const char *base_dir) {
    if (SK.loaded) return;
    char cu_p[512], ptx_p[512];
    snprintf(cu_p,  sizeof(cu_p),  "%s/src/stream_kernels.cu", base_dir);
    snprintf(ptx_p, sizeof(ptx_p), "%s/src/stream_kernels.ptx", base_dir);
    SK.mod = gpu_compile_ptx_file(cu_p, ptx_p);
    SK.cx_conv8_stream          = gpu_fn(SK.mod, "cx_conv8_stream");
    SK.loxo_ortho_r32_stream    = gpu_fn(SK.mod, "loxo_ortho_r32_stream");
    SK.cx_boltz_ema32_stream    = gpu_fn(SK.mod, "cx_boltz_ema32_stream");
    SK.holo_cayley_dyn64_stream = gpu_fn(SK.mod, "holo_cayley_dyn64_stream");
    SK.cx_loc_boltz32_stream    = gpu_fn(SK.mod, "cx_loc_boltz32_stream");
    SK.loaded = 1;
}

typedef struct {
    CUdeviceptr conv_r, conv_i;       /* (8, D) */
    CUdeviceptr ortho_mr, ortho_mi;   /* (H, 32, 32) */
    CUdeviceptr ema_rr, ema_ri;       /* (H, 8, 32) */
    CUdeviceptr holo_state;           /* (H, 128) */
    CUdeviceptr loc_kr, loc_ki;       /* (H, 256, 32) */
    CUdeviceptr loc_vr, loc_vi;       /* (H, 256, 32) */
} StreamLayerState;

typedef struct {
    ModelCfg cfg;
    int pos;
    int prebuilt;
    StreamLayerState L[MAX_LAYERS];
} StreamState;

static int arm_supports_stream(ModelCfg c) {
    return (c.is_cx && !c.looped && c.mixer_mode == 14 && !c.use_house
            && c.use_conv4 == 8 && c.use_ema && c.use_holo == 2 && c.use_loc_boltz);
}

static size_t stream_layer_floats(ModelCfg c) {
    size_t D = (size_t)c.dim, H = (size_t)c.n_heads;
    return 2 * (8 * D)
         + 2 * (H * DH32 * DH32)
         + 2 * (H * EMA_M * DH32)
         + (H * 128)
         + 4 * (H * STREAM_LOC_W * DH32);
}

static void stream_state_init(StreamState *ST, ModelCfg c) {
    memset(ST, 0, sizeof(*ST));
    ST->cfg = c;
    ST->pos = 0;
    size_t D = (size_t)c.dim, H = (size_t)c.n_heads;
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ST->L[l];
        sl->conv_r     = gpu_alloc(8 * D * sizeof(float));
        sl->conv_i     = gpu_alloc(8 * D * sizeof(float));
        sl->ortho_mr   = gpu_alloc(H * DH32 * DH32 * sizeof(float));
        sl->ortho_mi   = gpu_alloc(H * DH32 * DH32 * sizeof(float));
        sl->ema_rr     = gpu_alloc(H * EMA_M * DH32 * sizeof(float));
        sl->ema_ri     = gpu_alloc(H * EMA_M * DH32 * sizeof(float));
        sl->holo_state = gpu_alloc(H * 128 * sizeof(float));
        sl->loc_kr     = gpu_alloc(H * STREAM_LOC_W * DH32 * sizeof(float));
        sl->loc_ki     = gpu_alloc(H * STREAM_LOC_W * DH32 * sizeof(float));
        sl->loc_vr     = gpu_alloc(H * STREAM_LOC_W * DH32 * sizeof(float));
        sl->loc_vi     = gpu_alloc(H * STREAM_LOC_W * DH32 * sizeof(float));
    }
}

static void stream_state_reset(StreamState *ST) {
    ModelCfg c = ST->cfg;
    size_t D = (size_t)c.dim, H = (size_t)c.n_heads;
    ST->pos = 0;
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ST->L[l];
        gpu_zero(sl->conv_r,     8 * D);
        gpu_zero(sl->conv_i,     8 * D);
        gpu_zero(sl->ortho_mr,   H * DH32 * DH32);
        gpu_zero(sl->ortho_mi,   H * DH32 * DH32);
        gpu_zero(sl->ema_rr,     H * EMA_M * DH32);
        gpu_zero(sl->ema_ri,     H * EMA_M * DH32);
        gpu_zero(sl->holo_state, H * 128);
        gpu_zero(sl->loc_kr,     H * STREAM_LOC_W * DH32);
        gpu_zero(sl->loc_ki,     H * STREAM_LOC_W * DH32);
        gpu_zero(sl->loc_vr,     H * STREAM_LOC_W * DH32);
        gpu_zero(sl->loc_vi,     H * STREAM_LOC_W * DH32);
    }
}

static void stream_state_copy(StreamState *dst, const StreamState *src) {
    ModelCfg c = src->cfg;
    size_t D = (size_t)c.dim, H = (size_t)c.n_heads;
    dst->pos = src->pos;
    for (int l = 0; l < c.n_layers; l++) {
        const StreamLayerState *s = &src->L[l];
        StreamLayerState *d = &dst->L[l];
        CU_CHK(G.cuMemcpyDtoD(d->conv_r,     s->conv_r,     8 * D * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->conv_i,     s->conv_i,     8 * D * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->ortho_mr,   s->ortho_mr,   H * DH32 * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->ortho_mi,   s->ortho_mi,   H * DH32 * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->ema_rr,     s->ema_rr,     H * EMA_M * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->ema_ri,     s->ema_ri,     H * EMA_M * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->holo_state, s->holo_state, H * 128 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->loc_kr,     s->loc_kr,     H * STREAM_LOC_W * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->loc_ki,     s->loc_ki,     H * STREAM_LOC_W * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->loc_vr,     s->loc_vr,     H * STREAM_LOC_W * DH32 * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(d->loc_vi,     s->loc_vi,     H * STREAM_LOC_W * DH32 * sizeof(float)));
    }
}

static void stream_state_free(StreamState *ST) {
    for (int l = 0; l < ST->cfg.n_layers; l++) {
        StreamLayerState *sl = &ST->L[l];
        G.cuMemFree(sl->conv_r); G.cuMemFree(sl->conv_i);
        G.cuMemFree(sl->ortho_mr); G.cuMemFree(sl->ortho_mi);
        G.cuMemFree(sl->ema_rr); G.cuMemFree(sl->ema_ri);
        G.cuMemFree(sl->holo_state);
        G.cuMemFree(sl->loc_kr); G.cuMemFree(sl->loc_ki);
        G.cuMemFree(sl->loc_vr); G.cuMemFree(sl->loc_vi);
    }
}

/* Tier-A Binary State Save / Load (`M_repo`, `K_repo`, `ema`, `conv`, `loc_ring`) */
static void stream_state_save(const StreamState *ST, const char *path) {
    ModelCfg c = ST->cfg;
    size_t D = (size_t)c.dim, H = (size_t)c.n_heads;
    size_t max_buf = H * STREAM_LOC_W * DH32;
    float *tmp = (float *)malloc(max_buf * sizeof(float));
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); exit(1); }
    uint32_t hdr[6] = {STREAM_STATE_MAGIC, 1u, (uint32_t)c.n_layers, (uint32_t)c.dim, (uint32_t)c.n_heads, (uint32_t)ST->pos};
    fwrite(hdr, sizeof(uint32_t), 6, f);
    #define DUMP_BUF(ptr, nf) do { \
        CU_CHK(G.cuMemcpyDtoH(tmp, (ptr), (nf) * sizeof(float))); \
        fwrite(tmp, sizeof(float), (nf), f); \
    } while (0)
    for (int l = 0; l < c.n_layers; l++) {
        const StreamLayerState *sl = &ST->L[l];
        DUMP_BUF(sl->conv_r, 8 * D); DUMP_BUF(sl->conv_i, 8 * D);
        DUMP_BUF(sl->ortho_mr, H * DH32 * DH32); DUMP_BUF(sl->ortho_mi, H * DH32 * DH32);
        DUMP_BUF(sl->ema_rr, H * EMA_M * DH32); DUMP_BUF(sl->ema_ri, H * EMA_M * DH32);
        DUMP_BUF(sl->holo_state, H * 128);
        DUMP_BUF(sl->loc_kr, H * STREAM_LOC_W * DH32); DUMP_BUF(sl->loc_ki, H * STREAM_LOC_W * DH32);
        DUMP_BUF(sl->loc_vr, H * STREAM_LOC_W * DH32); DUMP_BUF(sl->loc_vi, H * STREAM_LOC_W * DH32);
    }
    #undef DUMP_BUF
    fclose(f);
    free(tmp);
    fprintf(stderr, "[state] saved %.2f MB (pos=%d) -> %s\n",
            (double)(c.n_layers * stream_layer_floats(c) * sizeof(float)) / 1e6, ST->pos, path);
}

static void stream_state_load(StreamState *ST, const char *path) {
    ModelCfg c = ST->cfg;
    size_t D = (size_t)c.dim, H = (size_t)c.n_heads;
    size_t max_buf = H * STREAM_LOC_W * DH32;
    float *tmp = (float *)malloc(max_buf * sizeof(float));
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    uint32_t hdr[6];
    if (fread(hdr, sizeof(uint32_t), 6, f) != 6 || hdr[0] != STREAM_STATE_MAGIC ||
        hdr[2] != (uint32_t)c.n_layers || hdr[3] != (uint32_t)c.dim || hdr[4] != (uint32_t)c.n_heads) {
        fprintf(stderr, "Bad or mismatched stream state: %s\n", path); exit(1);
    }
    ST->pos = (int)hdr[5];
    #define LOAD_BUF(ptr, nf) do { \
        if (fread(tmp, sizeof(float), (nf), f) != (nf)) { fprintf(stderr, "Truncated state: %s\n", path); exit(1); } \
        CU_CHK(G.cuMemcpyHtoD((ptr), tmp, (nf) * sizeof(float))); \
    } while (0)
    for (int l = 0; l < c.n_layers; l++) {
        StreamLayerState *sl = &ST->L[l];
        LOAD_BUF(sl->conv_r, 8 * D); LOAD_BUF(sl->conv_i, 8 * D);
        LOAD_BUF(sl->ortho_mr, H * DH32 * DH32); LOAD_BUF(sl->ortho_mi, H * DH32 * DH32);
        LOAD_BUF(sl->ema_rr, H * EMA_M * DH32); LOAD_BUF(sl->ema_ri, H * EMA_M * DH32);
        LOAD_BUF(sl->holo_state, H * 128);
        LOAD_BUF(sl->loc_kr, H * STREAM_LOC_W * DH32); LOAD_BUF(sl->loc_ki, H * STREAM_LOC_W * DH32);
        LOAD_BUF(sl->loc_vr, H * STREAM_LOC_W * DH32); LOAD_BUF(sl->loc_vi, H * STREAM_LOC_W * DH32);
    }
    #undef LOAD_BUF
    fclose(f);
    free(tmp);
    fprintf(stderr, "[state] loaded %.2f MB (pos=%d) <- %s\n",
            (double)(c.n_layers * stream_layer_floats(c) * sizeof(float)) / 1e6, ST->pos, path);
}

static void stream_prebuild_model(Model *M, StreamState *ST) {
    if (ST->prebuilt) return;
    ModelCfg cfg = M->cfg;
    int H = cfg.n_heads;
    int HP = H * (DH32 / 2);
    int nK = H * EMA_M * EMA_M;
    for (int l = 0; l < cfg.n_layers; l++) {
        CUdeviceptr eta = ptr_off(M->p, M->L[l].eta);
        CUdeviceptr om  = ptr_off(M->p, M->L[l].omega);
        CUdeviceptr rg  = ptr_off(M->p, M->L[l].raw_gamma);
        void *ar[] = {&eta, &om, &rg, &M->sl2c_Rr[l], &M->sl2c_Ri[l], &HP};
        launch1d(K.sl2c_build_rotors, HP, 64, ar);

        CUdeviceptr rc = ptr_off(M->p, M->L[l].bessel_c);
        CUdeviceptr rr = ptr_off(M->p, M->L[l].bessel_r);
        void *ab[] = {&rc, &rr, &M->bessel_K[l], &nK};
        launch1d(K.bessel_K_fwd, nK, 64, ab);
    }
    ST->prebuilt = 1;
}

/* Stream `T` bytes (`1 <= T <= W->max_T`, `B = 1`) through all layers in O(T) time & O(1) state.
   Writes logits for all `T` positions to `W->logits` (last byte at `(T-1)*VOCAB`), advances `ST->pos += T`. */
static void model_stream_chunk(Model *M, Workspace *W, StreamState *ST, const int *tokens, int T) {
    stream_prebuild_model(M, ST);
    ModelCfg cfg = M->cfg;
    int D = cfg.dim, H = cfg.n_heads, F = cfg.ffn_dim;
    int norm_blk = (D <= 128) ? 128 : 256;
    int pos0 = ST->pos;
    int is_init = (pos0 == 0) ? 1 : 0;

    CU_CHK(G.cuMemcpyHtoD(W->d_idx, tokens, (size_t)T * sizeof(int)));
    CUdeviceptr er = ptr_off(M->p, M->emb_r), ei = ptr_off(M->p, M->emb_i);
    void *aemb[] = {&W->d_idx, &er, &ei, &W->z0_r, &W->z0_i, &T, &D};
    launch_grid(K.embed_cx_fwd, T, 1, D, aemb);

    CUdeviceptr cur_r = W->z0_r, cur_i = W->z0_i;
    float h_step = 1.0f;
    int TD = T * D, TH = T * H, TF = T * F;

    for (int l = 0; l < cfg.n_layers; l++) {
        LayerOff *o = &M->L[l];
        StepAct *s = &W->S[l];
        StreamLayerState *sl = &ST->L[l];

        CU_CHK(G.cuMemcpyDtoD(s->in_r, cur_r, (size_t)TD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(s->in_i, cur_i, (size_t)TD * sizeof(float)));

        /* Norm 1 */
        CUdeviceptr nw1 = ptr_off(M->p, o->norm1);
        void *an1[] = {&s->in_r, &s->in_i, &nw1, &s->n1_r, &s->n1_i, &s->ir1, &T, &D};
        launch_grid(K.cx_rmsnorm_fwd, T, 1, norm_blk, an1);

        /* Streaming 8-tap complex conv */
        CUdeviceptr cr = ptr_off(M->p, o->conv_r), ci = ptr_off(M->p, o->conv_i);
        void *ac[] = {&s->n1_r, &s->n1_i, &cr, &ci, &sl->conv_r, &sl->conv_i, &s->c1_r, &s->c1_i, &T, &D, &pos0};
        launch1d(SK.cx_conv8_stream, D, 256, ac);
        CUdeviceptr m1r = s->c1_r, m1i = s->c1_i;

        /* Q, K, V projections + V0 skip */
        gpu_cx_linear_fwd(T, D, D, m1r, m1i, ptr_off(M->p, o->wqr), ptr_off(M->p, o->wqi), s->qr, s->qi);
        gpu_cx_linear_fwd(T, D, D, m1r, m1i, ptr_off(M->p, o->wkr), ptr_off(M->p, o->wki), s->kr, s->ki);
        gpu_cx_linear_fwd(T, D, D, m1r, m1i, ptr_off(M->p, o->wvr), ptr_off(M->p, o->wvi), s->vr, s->vi);
        if (cfg.use_v0_skip && l >= 1) {
            CUdeviceptr vlam = ptr_off(M->p, o->vlam);
            void *av0[] = {&W->S[0].vr, &W->S[0].vi, &s->vr, &s->vi, &vlam, &TD};
            launch1d(K.v0_blend_fwd, TD, 256, av0);
        }

        /* Sharp Q/K unitnorm + V unitnorm */
        if (cfg.use_sharp) {
            CUdeviceptr qs = ptr_off(M->p, o->q_sharp), ks = ptr_off(M->p, o->k_sharp);
            void *aq[] = {&s->qr, &s->qi, &qs, &s->qnr, &s->qni, &s->qir, &T, &H};
            void *ak[] = {&s->kr, &s->ki, &ks, &s->knr, &s->kni, &s->kir, &T, &H};
            launch_grid(K.cx_head32_sharp_unitnorm_fwd, TH, 1, DH32, aq);
            launch_grid(K.cx_head32_sharp_unitnorm_fwd, TH, 1, DH32, ak);
        } else {
            void *aq[] = {&s->qr, &s->qi, &s->qnr, &s->qni, &s->qir, &T, &H};
            void *ak[] = {&s->kr, &s->ki, &s->knr, &s->kni, &s->kir, &T, &H};
            launch_grid(K.cx_head32_unitnorm_fwd, TH, 1, DH32, aq);
            launch_grid(K.cx_head32_unitnorm_fwd, TH, 1, DH32, ak);
        }
        void *av[] = {&s->vr, &s->vi, &s->vnr, &s->vni, &s->vir, &T, &H};
        launch_grid(K.cx_head32_unitnorm_fwd, TH, 1, DH32, av);

        /* Write gate s_raw */
        int nctrl = H;
        if (cfg.phase_gate) {
            gpu_gemm(0, 1, T, nctrl, D, 1.0f, m1r, ptr_off(M->p, o->ctrl_w),  0.0f, s->ctrl);
            gpu_gemm(0, 1, T, nctrl, D, 1.0f, m1i, ptr_off(M->p, o->ctrl_wi), 1.0f, s->ctrl);
        } else {
            void *am[] = {&m1r, &m1i, &s->mag, &TD};
            launch1d(K.cx_mag_fwd, TD, 256, am);
            gpu_gemm(0, 1, T, nctrl, D, 1.0f, s->mag, ptr_off(M->p, o->ctrl_w), 0.0f, s->ctrl);
        }
        CUdeviceptr cb = ptr_off(M->p, o->ctrl_b);
        void *ab[] = {&s->ctrl, &cb, &T, &nctrl};
        launch1d(K.add_row_bias, TH, 256, ab);

        /* Geodesic query deformation */
        CUdeviceptr q_use_r = s->qnr, q_use_i = s->qni;
        if (cfg.use_geo) {
            CUdeviceptr gp = ptr_off(M->p, o->geo_pole), gg = ptr_off(M->p, o->geo_gamma);
            void *ag[] = {&s->qnr, &s->qni, &gp, &gg, &s->psi_r, &s->psi_i, &T, &H};
            launch_grid(K.geodesic_exp64_fwd, TH, 1, 32, ag);
            q_use_r = s->psi_r; q_use_i = s->psi_i;
        }

        /* Comp 1: Streaming Rank-32 Eq. 2 Ortho */
        int use_rot = cfg.ortho_rot;
        void *ao[] = {&q_use_r, &q_use_i, &s->knr, &s->kni, &s->vnr, &s->vni,
                      &M->sl2c_Rr[l], &M->sl2c_Ri[l], &s->ctrl,
                      &sl->ortho_mr, &sl->ortho_mi, &s->yr, &s->yi, &T, &H, &use_rot};
        launch_grid(SK.loxo_ortho_r32_stream, 1, H, 256, ao);

        /* Comp 3: Streaming Boltzmann EMA-32 */
        CUdeviceptr ezr = ptr_off(M->p, o->ema_zr), ezi = ptr_off(M->p, o->ema_zi);
        CUdeviceptr eal = ptr_off(M->p, o->ema_alpha), ebe = ptr_off(M->p, o->ema_beta), egn = ptr_off(M->p, o->ema_gain);
        void *ae[] = {&s->qnr, &s->qni, &s->vnr, &s->vni, &ezr, &ezi, &eal, &ebe, &egn,
                      &sl->ema_rr, &sl->ema_ri, &s->yr, &s->yi, &T, &H};
        launch_grid(SK.cx_boltz_ema32_stream, 1, H, EMA_M * DH32, ae);

        /* Comp 2: Streaming 64D Cayley Holonomy + Online Eq. 3 Bessel */
        CUdeviceptr rc = ptr_off(M->p, o->bessel_c), rr = ptr_off(M->p, o->bessel_r);
        CUdeviceptr cg = ptr_off(M->p, o->bessel_cgain);
        CUdeviceptr sp = ptr_off(M->p, o->s_pole), hgn = ptr_off(M->p, o->holo_gain);
        void *ahc[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                       &ezr, &ezi, &M->bessel_K[l], &rc, &rr, &cg, &sp, &hgn,
                       &sl->holo_state, &s->yr, &s->yi, &T, &H, &is_init};
        launch_grid(SK.holo_cayley_dyn64_stream, 1, H, 32, ahc);

        /* Comp 4: Streaming Local W=256 Loxo-Rel Complex Boltzmann */
        CUdeviceptr lom = ptr_off(M->p, o->loc_omega);
        CUdeviceptr lbe = ptr_off(M->p, o->loc_beta), lga = ptr_off(M->p, o->loc_gamma), lgn = ptr_off(M->p, o->loc_gain);
        void *alb[] = {&s->qnr, &s->qni, &s->knr, &s->kni, &s->vnr, &s->vni,
                       &lom, &lbe, &lga, &lgn,
                       &sl->loc_kr, &sl->loc_ki, &sl->loc_vr, &sl->loc_vi,
                       &s->yr, &s->yi, &T, &H, &pos0};
        launch_grid(SK.cx_loc_boltz32_stream, 1, H, 32, alb);

        /* Head RMSNorm + Out Proj + Residual 1 */
        CUdeviceptr hn = ptr_off(M->p, o->head_norm);
        void *ahn[] = {&s->yr, &s->yi, &hn, &s->ynr, &s->yni, &s->yir, &T, &H};
        launch_grid(K.cx_head32_rmsnorm_fwd, TH, 1, DH32, ahn);
        gpu_cx_linear_fwd(T, D, D, s->ynr, s->yni, ptr_off(M->p, o->wor), ptr_off(M->p, o->woi), W->tmpr, W->tmpi);

        CU_CHK(G.cuMemcpyDtoD(s->mid_r, s->in_r, (size_t)TD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(s->mid_i, s->in_i, (size_t)TD * sizeof(float)));
        void *ar1[] = {&s->mid_r, &W->tmpr, &h_step, &TD}; launch1d(K.add_scaled_vec, TD, 256, ar1);
        void *ai1[] = {&s->mid_i, &W->tmpi, &h_step, &TD}; launch1d(K.add_scaled_vec, TD, 256, ai1);

        /* Norm 2 + Split-SwiGLU FFN + Residual 2 */
        CUdeviceptr nw2 = ptr_off(M->p, o->norm2);
        void *an2[] = {&s->mid_r, &s->mid_i, &nw2, &s->n2_r, &s->n2_i, &s->ir2, &T, &D};
        launch_grid(K.cx_rmsnorm_fwd, T, 1, norm_blk, an2);

        gpu_cx_linear_fwd(T, F, D, s->n2_r, s->n2_i, ptr_off(M->p, o->w1r), ptr_off(M->p, o->w1i), s->u_r, s->u_i);
        gpu_cx_linear_fwd(T, F, D, s->n2_r, s->n2_i, ptr_off(M->p, o->w2r), ptr_off(M->p, o->w2i), s->v_r, s->v_i);
        void *asr[] = {&s->u_r, &s->v_r, &s->s_r, &TF}; launch1d(K.swiglu_fwd, TF, 256, asr);
        void *asi[] = {&s->u_i, &s->v_i, &s->s_i, &TF}; launch1d(K.swiglu_fwd, TF, 256, asi);
        gpu_cx_linear_fwd(T, D, F, s->s_r, s->s_i, ptr_off(M->p, o->w3r), ptr_off(M->p, o->w3i), W->tmpr, W->tmpi);

        CU_CHK(G.cuMemcpyDtoD(W->fn_r, s->mid_r, (size_t)TD * sizeof(float)));
        CU_CHK(G.cuMemcpyDtoD(W->fn_i, s->mid_i, (size_t)TD * sizeof(float)));
        void *ar2[] = {&W->fn_r, &W->tmpr, &h_step, &TD}; launch1d(K.add_scaled_vec, TD, 256, ar2);
        void *ai2[] = {&W->fn_i, &W->tmpi, &h_step, &TD}; launch1d(K.add_scaled_vec, TD, 256, ai2);
        cur_r = W->fn_r; cur_i = W->fn_i;
    }

    /* Final norm + tied readout */
    CUdeviceptr nf = ptr_off(M->p, M->norm_f);
    CU_CHK(G.cuMemcpyDtoD(W->tmpr2, cur_r, (size_t)TD * sizeof(float)));
    CU_CHK(G.cuMemcpyDtoD(W->tmpi2, cur_i, (size_t)TD * sizeof(float)));
    void *anf[] = {&W->tmpr2, &W->tmpi2, &nf, &W->fn_r, &W->fn_i, &W->fn_ir, &T, &D};
    launch_grid(K.cx_rmsnorm_fwd, T, 1, norm_blk, anf);
    gpu_gemm(0, 1, T, VOCAB, D, 1.0f, W->fn_r, ptr_off(M->p, M->emb_r), 0.0f, W->logits);
    gpu_gemm(0, 1, T, VOCAB, D, 1.0f, W->fn_i, ptr_off(M->p, M->emb_i), 1.0f, W->logits);

    ST->pos += T;
}

static void stream_prefill_bytes(Model *M, Workspace *W, StreamState *ST, const uint8_t *data, size_t n) {
    int chunk_sz = (W->max_T < 512) ? W->max_T : 512;
    int *toks = (int *)malloc((size_t)chunk_sz * sizeof(int));
    size_t off = 0;
    while (off < n) {
        int cur = (int)((n - off < (size_t)chunk_sz) ? (n - off) : (size_t)chunk_sz);
        for (int i = 0; i < cur; i++) toks[i] = (int)data[off + (size_t)i];
        model_stream_chunk(M, W, ST, toks, cur);
        off += (size_t)cur;
    }
    free(toks);
}

/* Exact O(1)-per-byte streaming generation with optional top-p, stop-brace, and mild line-loop guard */
static void generate_stream(Model *M, Workspace *W, StreamState *ST, const char *prompt,
                            int max_new, float temp, float top_p, float rep_pen, int stop_brace,
                            uint64_t seed, char *out, int max_out) {
    size_t plen = strlen(prompt);
    if (plen > 0) {
        stream_prefill_bytes(M, W, ST, (const uint8_t *)prompt, plen);
    } else if (ST->pos == 0) {
        int nl = '\n';
        model_stream_chunk(M, W, ST, &nl, 1);
    }

    Rng rng = {seed};
    float hlog[VOCAB];
    int depth = 1, in_str = 0, esc = 0;
    int pos = 0;
    int last_logits_off = (plen > 0) ? (int)((plen - 1) % (size_t)((W->max_T < 512) ? W->max_T : 512)) : 0;

    for (int step = 0; step < max_new && pos + 1 < max_out; step++) {
        CU_CHK(G.cuMemcpyDtoH(hlog, W->logits + (size_t)last_logits_off * VOCAB * sizeof(float), VOCAB * sizeof(float)));

        /* Optional mild recent-ngram repetition penalty (breaks exact line-copy loops cleanly) */
        if (rep_pen > 1.001f && pos >= 8) {
            int win = (pos < 96) ? pos : 96;
            for (int k = 1; k <= win - 4; k++) {
                int j = pos - k;
                if (j >= 4 && out[j - 1] == out[pos - 1] && out[j - 2] == out[pos - 2] &&
                    out[j - 3] == out[pos - 3] && out[j - 4] == out[pos - 4]) {
                    int next_b = (unsigned char)out[j];
                    if (hlog[next_b] > 0.0f) hlog[next_b] /= rep_pen;
                    else hlog[next_b] *= rep_pen;
                }
            }
        }

        int pick = 0;
        if (temp <= 1e-5f) {
            float bv = -1e30f;
            for (int v = 0; v < VOCAB; v++) if (hlog[v] > bv) { bv = hlog[v]; pick = v; }
        } else {
            float mx = -1e30f;
            for (int v = 0; v < VOCAB; v++) if (hlog[v] > mx) mx = hlog[v];
            float sum = 0.0f;
            for (int v = 0; v < VOCAB; v++) { hlog[v] = expf((hlog[v] - mx) / temp); sum += hlog[v]; }
            if (top_p > 0.0f && top_p < 0.999f) {
                int ord[VOCAB];
                for (int v = 0; v < VOCAB; v++) { hlog[v] /= sum; ord[v] = v; }
                for (int i = 0; i < VOCAB; i++) {
                    int best = i;
                    for (int j = i + 1; j < VOCAB; j++) if (hlog[ord[j]] > hlog[ord[best]]) best = j;
                    int tmp = ord[i]; ord[i] = ord[best]; ord[best] = tmp;
                }
                float cum = 0.0f; int cut = 1;
                for (int i = 0; i < VOCAB; i++) { cum += hlog[ord[i]]; cut = i + 1; if (cum >= top_p) break; }
                float u = rng_f32(&rng) * cum, acc = 0.0f;
                pick = ord[0];
                for (int i = 0; i < cut; i++) { acc += hlog[ord[i]]; if (acc >= u) { pick = ord[i]; break; } }
            } else {
                float u = rng_f32(&rng) * sum, acc = 0.0f;
                for (int v = 0; v < VOCAB; v++) { acc += hlog[v]; if (acc >= u) { pick = v; break; } }
            }
        }
        if (pick == 0) break; /* EOT */
        out[pos++] = (char)(unsigned char)pick;

        if (stop_brace) {
            if (in_str) {
                if (esc) esc = 0;
                else if (pick == '\\') esc = 1;
                else if (pick == '"') in_str = 0;
            } else {
                if (pick == '"') in_str = 1;
                else if (pick == '{') depth++;
                else if (pick == '}') { depth--; if (depth == 0) break; }
            }
        }

        if (step + 1 < max_new) {
            model_stream_chunk(M, W, ST, &pick, 1);
            last_logits_off = 0;
        }
    }
    out[pos] = '\0';
}

/* Exact equivalence & throughput self-test:
   Verifies batch `model_forward(1, 64)` vs `stream(64)` vs `stream(40) -> save -> load -> 24x stream(1)`! */
static void run_stream_verify(ArmKind kind, const char *base_dir, const char *load_path) {
    stream_kernels_load(base_dir);
    ModelCfg cfg = make_cfg(kind, 4, 0);
    if (!arm_supports_stream(cfg)) { fprintf(stderr, "Arm %s not supported by stream_verify\n", ARM_NAMES[kind]); exit(1); }
    Model M; model_init(&M, cfg, 42ULL);
    if (load_path && load_path[0]) model_load(&M, load_path);

    int T = 64;
    int toks[64];
    const char *sample = "namespace spinor\npub fn dot_cx(a: [f32], b: [f32]) -> f32 {\n    ";
    for (int i = 0; i < T; i++) toks[i] = (unsigned char)sample[i % (int)strlen(sample)];

    Workspace W; ws_init(&W, cfg, 1, 512, cfg.default_K);
    /* 1. Reference batch forward */
    CU_CHK(G.cuMemcpyHtoD(W.d_idx, toks, (size_t)T * sizeof(int)));
    model_forward(&M, &W, 1, T, cfg.default_K, 0, NULL);
    float ref[VOCAB], s_all[VOCAB], s_split[VOCAB];
    CU_CHK(G.cuMemcpyDtoH(ref, W.logits + (size_t)(T - 1) * VOCAB * sizeof(float), VOCAB * sizeof(float)));

    /* 2. Full 64-byte chunk stream */
    StreamState ST; stream_state_init(&ST, cfg);
    stream_state_reset(&ST);
    model_stream_chunk(&M, &W, &ST, toks, T);
    CU_CHK(G.cuMemcpyDtoH(s_all, W.logits + (size_t)(T - 1) * VOCAB * sizeof(float), VOCAB * sizeof(float)));

    /* 3. Split: prefill 40 bytes -> Tier-A save/load -> 24 single-byte O(1) decode steps! */
    stream_state_reset(&ST);
    model_stream_chunk(&M, &W, &ST, toks, 40);
    const char *tmp_state = "/tmp/spinor_verify_test.state";
    stream_state_save(&ST, tmp_state);
    stream_state_reset(&ST);
    stream_state_load(&ST, tmp_state);
    for (int i = 40; i < T; i++) model_stream_chunk(&M, &W, &ST, &toks[i], 1);
    CU_CHK(G.cuMemcpyDtoH(s_split, W.logits, VOCAB * sizeof(float)));
    remove(tmp_state);

    float err_all = 0.0f, err_split = 0.0f;
    for (int v = 0; v < VOCAB; v++) {
        float e1 = fabsf(ref[v] - s_all[v]);
        float e2 = fabsf(ref[v] - s_split[v]);
        if (e1 > err_all) err_all = e1;
        if (e2 > err_split) err_split = e2;
    }

    /* 4. Measure real O(1) single-byte decode speed (128 tokens after 512-byte prefill) */
    stream_state_reset(&ST);
    int pre[512]; for (int i = 0; i < 512; i++) pre[i] = toks[i % T];
    CU_CHK(G.cuCtxSynchronize());
    double tp0 = now_sec();
    model_stream_chunk(&M, &W, &ST, pre, 512);
    CU_CHK(G.cuCtxSynchronize());
    double tp1 = now_sec();
    int tok = 'a';
    for (int i = 0; i < 128; i++) model_stream_chunk(&M, &W, &ST, &tok, 1);
    CU_CHK(G.cuCtxSynchronize());
    double tp2 = now_sec();

    printf("=== STREAM VERIFY [%s] ===\n", ARM_NAMES[kind]);
    printf("  max_logit_err (chunk64 vs batch64)              = %.3e\n", err_all);
    printf("  max_logit_err (40->save/load->24x1 vs batch64)  = %.3e\n", err_split);
    printf("  prefill 512B: %.1f ms (%.1f KB/s) | O(1) decode 128B: %.1f ms (%.1f B/s, %.2f ms/B)\n",
           (tp1 - tp0) * 1e3, 512.0 / ((tp1 - tp0) * 1e3),
           (tp2 - tp1) * 1e3, 128.0 / (tp2 - tp1), (tp2 - tp1) * 1e3 / 128.0);

    stream_state_free(&ST); ws_free(&W); model_free(&M);
    if (err_all > 5e-3f || err_split > 5e-3f) { fprintf(stderr, "STREAM VERIFY FAILED!\n"); exit(1); }
}

/* Persistent hot-GPU stdin/stdout daemon for `pi_blood.py` & Phase 3 RL:
   Protocol:
     Client sends: "REQ <max_tok> <temp> <top_p> <rep_pen> <stop_brace> <seed> <prompt_len>\n" + <prompt_len raw bytes>
     Server replies: "OK <out_len> <ms>\n" + <out_len raw bytes>
     Client sends: "QUIT\n" to exit cleanly.
   Resets Tier-A `base_ST -> work_ST` in ~36 microseconds via GPU DtoD copy! */
static void run_stream_serve(ArmKind kind, const char *base_dir, const char *load_path, const char *init_state) {
    stream_kernels_load(base_dir);
    ModelCfg cfg = make_cfg(kind, 4, 0);
    if (!arm_supports_stream(cfg)) { fprintf(stderr, "Arm %s not supported by serve\n", ARM_NAMES[kind]); exit(1); }
    Model M; model_init(&M, cfg, 42ULL);
    if (load_path && load_path[0]) model_load(&M, load_path);
    Workspace W; ws_init(&W, cfg, 1, 512, cfg.default_K);
    StreamState base_ST, work_ST;
    stream_state_init(&base_ST, cfg);
    stream_state_init(&work_ST, cfg);
    stream_state_reset(&base_ST);
    if (init_state && init_state[0]) stream_state_load(&base_ST, init_state);
    stream_prebuild_model(&M, &base_ST);
    work_ST.prebuilt = 1;

    fprintf(stdout, "READY %s pos=%d\n", ARM_NAMES[kind], base_ST.pos);
    fflush(stdout);

    char hdr[256];
    while (fgets(hdr, sizeof(hdr), stdin)) {
        if (strncmp(hdr, "QUIT", 4) == 0) break;
        int max_tok = 180, stop_b = 1;
        float temp = 0.35f, top_p = 0.90f, rep_pen = 1.18f;
        unsigned long long seed = 0, plen = 0;
        if (sscanf(hdr, "REQ %d %f %f %f %d %llu %llu",
                   &max_tok, &temp, &top_p, &rep_pen, &stop_b, &seed, &plen) != 7) {
            fprintf(stdout, "ERR bad_header\n");
            fflush(stdout);
            continue;
        }
        char *prompt = (char *)malloc((size_t)plen + 1);
        if (plen > 0 && fread(prompt, 1, (size_t)plen, stdin) != (size_t)plen) { free(prompt); break; }
        prompt[plen] = '\0';
        char *out = (char *)malloc((size_t)max_tok + 16);

        double t0 = now_sec();
        stream_state_copy(&work_ST, &base_ST);
        generate_stream(&M, &W, &work_ST, prompt, max_tok, temp, top_p, rep_pen, stop_b,
                        (uint64_t)seed * 997ULL + 7ULL, out, max_tok + 16);
        CU_CHK(G.cuCtxSynchronize());
        double ms = (now_sec() - t0) * 1e3;
        size_t olen = strlen(out);
        fprintf(stdout, "OK %zu %.1f\n", olen, ms);
        if (olen > 0) fwrite(out, 1, olen, stdout);
        fflush(stdout);
        free(prompt); free(out);
    }

    stream_state_free(&work_ST); stream_state_free(&base_ST);
    ws_free(&W); model_free(&M);
}

#endif

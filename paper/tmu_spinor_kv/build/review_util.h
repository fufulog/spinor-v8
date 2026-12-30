static double bpb_logits(const float *logits, int tgt, int *am_out) {
    float mx = logits[0]; int am = 0;
    for (int v = 1; v < 256; v++) if (logits[v] > mx) { mx = logits[v]; am = v; }
    double s = 0.0;
    for (int v = 0; v < 256; v++) s += exp((double)(logits[v] - mx));
    if (am_out) *am_out = am;
    return ((double)mx + log(s) - (double)logits[tgt]) / log(2.0);
}

/* Re-create texture objects with CU_TR_FILTER_MODE_LINEAR (1) for hardware bilinear subword merge! */
static void vtmu_set_linear_filter(VEngine *e, int linear) {
    CU_CHK(FC.cuStreamSynchronize(e->stream));
    VTMUDev hd;
    CU_CHK(G.cuMemcpyDtoH(&hd, e->tmu_dev, sizeof hd));
    V_CUDA_TEX_DESC td;
    memset(&td, 0, sizeof td);
    td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = 1; /* CLAMP */
    td.filterMode = linear ? 1 : 0; /* 1=LINEAR, 0=POINT */
    for (int l = 0; l < e->nl; l++) {
        VTMU_API.cuTexObjectDestroy(e->tmu_texK[l]);
        VTMU_API.cuTexObjectDestroy(e->tmu_texV[l]);
        V_CUDA_RES_DESC rk, rv;
        memset(&rk, 0, sizeof rk); rk.resType = 0; rk.res.array.hArray = e->tmu_arrK[l];
        memset(&rv, 0, sizeof rv); rv.resType = 0; rv.res.array.hArray = e->tmu_arrV[l];
        CU_CHK(VTMU_API.cuTexObjectCreate(&e->tmu_texK[l], &rk, &td, NULL));
        CU_CHK(VTMU_API.cuTexObjectCreate(&e->tmu_texV[l], &rv, &td, NULL));
        hd.texK[l] = e->tmu_texK[l];
        hd.texV[l] = e->tmu_texV[l];
    }
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev, &hd, sizeof hd));
}

static void vtmu_set_mip_mode(VEngine *e, int mode) {
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev + offsetof(VTMUDev, committed), &mode, sizeof mode));
}


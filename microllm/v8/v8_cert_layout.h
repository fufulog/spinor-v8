#pragma once
/* Shared Host/Device layout for Certified Post-Decode Hardware BC5_SNORM Pruning (Step 4 Route 2). */
typedef struct {
    unsigned long long texK[VMAXL];
    unsigned long long texV[VMAXL];
    unsigned long long G_dev;
    unsigned long long B_blk_dev;    /* float[VMAXL * VH * n_blk] */
    unsigned long long B_pref_dev;   /* float[VMAXL * VH * n_blk] */
    unsigned long long B_all_dev;    /* float[VMAXL * VH] */
    unsigned long long V_all_dev;    /* float[VMAXL * VH] */
    unsigned long long cert_w_dev;   /* float[VH * VTMU_SPLITS] */
    unsigned long long cert_m_dev;   /* float[VH * VTMU_SPLITS] */
    unsigned long long fb_mask_dev;  /* int[VH] */
    unsigned long long err_ub_dev;   /* float[VH] */
    unsigned long long counters_dev; /* unsigned long long[8] */
    int max_tok, horizon, n_blk, mode;
    int count_stats, wrapped;
    float eps, delta_tmu;
} VCertTMUDev;

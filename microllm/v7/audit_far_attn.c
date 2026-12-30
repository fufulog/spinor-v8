// Direction 4 (Step 4): Audit Spinor-V7 (6L x 8H = 48 heads) learned Comp-3
// Local Boltzmann Attention spectrum: loc_beta, loc_gain, loc_sink, empirical
// per-byte decay dg, RoPE-safe coordinate counts (Clue Sheet 2 Pi_B for B=64
// and sub-block B/4=16), and exact far-history attention mass Z_far / Z_total
// beyond VW=1024 on real 8 KB blood_val.bin files!
#include "../v6/shared.h"
#include "../fast/v6_engine.h"

static float softp(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

int main(int argc, char **argv) {
    const char *ckpt = argc > 1 ? argv[1] : "ckpts/blood_v7_6l_10k.bin";
    const char *split = argc > 2 ? argv[2] : "val";
    init_driver();
    Model m; from_ckpt(&m, ckpt);
    int nl = m.cfg.n_layers;
    float *p = malloc(m.n_params * sizeof(float));
    assert(p);
    CU_CHK(G.cuMemcpyDtoH(p, m.p, m.n_params * sizeof(float)));

    printf("=== SPINOR-V7 (%dL x %dH) COMP-3 LEARNED FREQUENCY & DECAY SPECTRUM ===\n", nl, VH);
    printf("L  H   beta    gain    sink    dg_b   dg0/B  e^(-1024*dg0)  safe(B=64) safe(B=16)  min|w|     max|w|\n");
    const float LIM64 = 1.57079632679f / 63.0f; // pi/2 / (B-1) for B=64
    const float LIM16 = 1.57079632679f / 15.0f; // pi/2 / (B/4-1) for sub-block 16
    int tot_safe64 = 0, tot_safe16 = 0, long_heads = 0;
    for (int l = 0; l < nl; l++) {
        LayerOff *o = &m.L[l];
        for (int h = 0; h < VH; h++) {
            float beta = softp(p[o->loc_beta + h]);
            float gain = p[o->loc_gain + h];
            float sink = p[o->loc_sink + h];
            float dgb  = p[o->loc_dg_b + h];
            float dg0  = 0.05f * softp(dgb); // baseline decay at zero projection
            int s64 = 0, s16 = 0;
            float mn = 1e30f, mx = 0.0f;
            for (int d = 0; d < 32; d++) {
                float w = fabsf(p[o->loc_omega + h * 32 + d]);
                if (w < LIM64) s64++;
                if (w < LIM16) s16++;
                if (w < mn) mn = w;
                if (w > mx) mx = w;
            }
            tot_safe64 += s64; tot_safe16 += s16;
            double reach1k = exp(-1024.0 * dg0);
            if (reach1k > 0.01) long_heads++;
            printf("%d  %d  %6.3f  %+6.3f  %+6.3f  %+6.3f  %.5f  %11.4e       %2d/32      %2d/32   %.2e   %.2e\n",
                   l, h, beta, gain, sink, dgb, dg0, reach1k, s64, s16, mn, mx);
        }
    }
    printf("Summary: mean RoPE-safe coords/head: B=64 -> %.1f/32, sub-block 16 -> %.1f/32; baseline reach1k>1%% heads: %d/%d\n",
           (double)tot_safe64 / (nl * VH), (double)tot_safe16 / (nl * VH), long_heads, nl * VH);

    // Now measure ACTUAL empirical G[t] slope and EXACT far-history attention mass Z_far/Z_tot
    // on a real 8,192 B blood_val.bin file using exact trainer forward (T=8192)!
    // Wait: engine_v2's local attention kernel caps at loc_w=1024; we extract Q, K, V, G at T=4096
    // via VEngine streaming (which gives exact layer-by-layer q, k, v, G!) on 4 real 8KB files!
    ByteData bd = open_split(split);
    // Find first file >= 8192 bytes
    const uint8_t *doc = NULL; size_t doc_len = 0;
    for (size_t off = 0; off < bd.len; ) {
        size_t end = off;
        while (end < bd.len && bd.data[end] != 0) end++;
        if (end - off >= 8192) { doc = bd.data + off; doc_len = end - off; break; }
        off = end + 1;
    }
    assert(doc && doc_len >= 8192);
    VEngine e; vinit(&e, &m);
    vreset(&e, 1);

    enum { N = 4096 };
    // Record rotated Q, rotated K, and cumulative G at every layer for N=4096 positions!
    // Use VState st.G and VRec qr/qi/kr/ki from VEngine at every 16-byte chunk!
    float *G_hist = malloc((size_t)nl * VH * N * sizeof(float));
    VC *Q_hist = malloc((size_t)nl * VH * N * 32 * sizeof(VC));
    VC *K_hist = malloc((size_t)nl * VH * N * 32 * sizeof(VC));
    assert(G_hist && Q_hist && K_hist);

    // Note: VEngine's v6_prep stores unrotated q,k in rec[l].qr/qi/kr/ki and cumulative G in st.layer[l].G!
    int tok[VT];
    for (int pos = 0; pos < N; pos += VT) {
        for (int i = 0; i < VT; i++) tok[i] = doc[pos + i];
        vrun(&e, tok, VT, NULL, NULL);
        for (int l = 0; l < nl; l++) {
            VRec rec;
            vout(&e, &rec, VB(&e, rec) + (size_t)l * sizeof(VRec), sizeof rec);
            // Read st.layer[l].G for the 16 positions we just wrote
            CUdeviceptr gbase = VS_PTR(&e, layer) + (size_t)l * sizeof(VLayerState) + offsetof(VLayerState, G);
            for (int h = 0; h < VH; h++) {
                float gh[VR];
                vout(&e, gh, gbase + (size_t)h * VR * sizeof(float), VR * sizeof(float));
                for (int i = 0; i < VT; i++) {
                    int t = pos + i;
                    G_hist[((size_t)l * VH + h) * N + t] = gh[t % VR];
                    for (int d = 0; d < 32; d++) {
                        int off = i * VD + h * 32 + d;
                        float om = p[m.L[l].loc_omega + h * 32 + d];
                        float cs = cosf(om * t), sn = sinf(om * t);
                        // rot = (cs, -sn); rot * z
                        float qr = rec.qr[off], qi = rec.qi[off];
                        float kr = rec.kr[off], ki = rec.ki[off];
                        Q_hist[(((size_t)l * VH + h) * N + t) * 32 + d] = (VC){cs * qr + sn * qi, cs * qi - sn * qr};
                        K_hist[(((size_t)l * VH + h) * N + t) * 32 + d] = (VC){cs * kr + sn * ki, cs * ki - sn * kr};
                    }
                }
            }
        }
    }

    printf("\n=== EMPIRICAL DECAY & EXACT FAR-HISTORY ATTENTION MASS (pos=2048..4095, window=1024, split=%s) ===\n", split);
    printf("L  H   emp_dg/B  dG(1024)  dG(2048)  mean_Zfar/Ztot  p95_Zfar/Ztot  max_Zfar/Ztot  mean_Zsink/Ztot\n");
    for (int l = 0; l < nl; l++) {
        LayerOff *o = &m.L[l];
        for (int h = 0; h < VH; h++) {
            float beta = softp(p[o->loc_beta + h]);
            float sink = p[o->loc_sink + h];
            const float *Gh = G_hist + ((size_t)l * VH + h) * N;
            const VC *Qh = Q_hist + ((size_t)l * VH + h) * N * 32;
            const VC *Kh = K_hist + ((size_t)l * VH + h) * N * 32;
            double dg_emp = (Gh[N - 1] - Gh[0]) / (double)(N - 1);
            double sum_far = 0.0, sum_sink = 0.0, max_far = 0.0;
            double fars[256]; int nf = 0;
            // Sample 128 query positions across [2048..4095] (stride 16)
            for (int t = 2048; t < N; t += 16) {
                double mx = (double)sink;
                static double sc[N];
                const VC *qt = Qh + (size_t)t * 32;
                float gt = Gh[t];
                for (int j = 0; j <= t; j++) {
                    const VC *kj = Kh + (size_t)j * 32;
                    float dot = 0.0f;
                    for (int d = 0; d < 32; d++) dot += qt[d].x * kj[d].x + qt[d].y * kj[d].y;
                    double s = (double)(beta * dot - (gt - Gh[j]));
                    sc[j] = s;
                    if (s > mx) mx = s;
                }
                double z_sink = exp((double)sink - mx);
                double z_far = 0.0, z_loc = 0.0;
                int w0 = t - 1023;
                for (int j = 0; j < w0; j++) z_far += exp(sc[j] - mx);
                for (int j = w0; j <= t; j++) z_loc += exp(sc[j] - mx);
                double z_tot = z_sink + z_far + z_loc;
                double rf = z_far / z_tot;
                sum_far += rf;
                sum_sink += z_sink / z_tot;
                if (rf > max_far) max_far = rf;
                fars[nf++] = rf;
            }
            // p95 of fars
            for (int i = 0; i < nf; i++)
                for (int j = i + 1; j < nf; j++)
                    if (fars[j] < fars[i]) { double tmp = fars[i]; fars[i] = fars[j]; fars[j] = tmp; }
            double p95 = fars[(int)(0.95 * (nf - 1))];
            if (sum_far / nf > 0.005 || p95 > 0.02 || h == 0 || h == 7) {
                printf("%d  %d   %.5f   %6.2f    %6.2f     %8.4f        %8.4f        %8.4f        %8.4f\n",
                       l, h, dg_emp, 1024.0 * dg_emp, 2048.0 * dg_emp, sum_far / nf, p95, max_far, sum_sink / nf);
            }
        }
    }
    free(G_hist); free(Q_hist); free(K_hist); free(p);
    model_free(&m); data_close(&bd);
    return 0;
}

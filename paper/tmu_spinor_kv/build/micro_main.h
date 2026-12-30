int main(void) {
    CuApi C = load_cuda();
    CHECK_CU(C.cuInit(0));
    CUdevice dev = 0;
    CHECK_CU(C.cuDeviceGet(&dev, 0));
    char name[128] = {0};
    int cc_maj = 0, cc_min = 0;
    CHECK_CU(C.cuDeviceGetName(name, sizeof(name), dev));
    CHECK_CU(C.cuDeviceGetAttribute(&cc_maj, 75, dev));
    CHECK_CU(C.cuDeviceGetAttribute(&cc_min, 76, dev));
    CUcontext ctx = NULL;
    CHECK_CU(C.cuCtxCreate(&ctx, 0, dev));
    fprintf(stderr,"[GPU] %s (SM %d.%d)\n", name, cc_maj, cc_min);

    char *ptx = compile_nvrtc_ptx("micro.cu", cc_maj, cc_min);
    CUmodule mod = NULL;
    CHECK_CU(C.cuModuleLoadData(&mod, ptx));
    free(ptx);

    CUfunction fn_enc, fn_dump, fn_fp16, fn_sw, fn_tmu;
    CHECK_CU(C.cuModuleGetFunction(&fn_enc, mod, "bc5_encode_4x4"));
    CHECK_CU(C.cuModuleGetFunction(&fn_dump, mod, "bc5_tmu_dump"));
    CHECK_CU(C.cuModuleGetFunction(&fn_fp16, mod, "attn_fp16"));
    CHECK_CU(C.cuModuleGetFunction(&fn_sw, mod, "attn_bc5_sw"));
    CHECK_CU(C.cuModuleGetFunction(&fn_tmu, mod, "attn_bc5_tmu"));

    int nch = 0;
    int bc5_fmt = probe_bc5_snorm_format(&C, fn_enc, fn_dump, &nch);
    if (bc5_fmt < 0) {
        fprintf(stderr, "ERROR: CU_AD_FORMAT_BC5_SNORM not matched!\n");
        return 1;
    }
    fprintf(stderr,"[VERIFIED] Hardware SM %d.%d BC5_SNORM confirmed: Format=0x%02x NumChannels=%d\n\n",
           cc_maj, cc_min, bc5_fmt, nch);

    /* Benchmark realistic unit-norm Spinor KV across T = 8192, 32768, 65536 (H=8, HD=32 -> D=256) */
    const int D = 256, H = 8, HD = 32;
    int Ts[3] = {8192, 32768, 65536};
    CUevent ev0, ev1;
    CHECK_CU(C.cuEventCreate(&ev0, 0));
    CHECK_CU(C.cuEventCreate(&ev1, 0));

    float h_beta[8] = {6.5f, 7.2f, 5.8f, 8.1f, 6.0f, 7.5f, 6.8f, 7.0f};
    float h_q[256 * 2];
    uint64_t rng = 0x123456789ABCDEFULL;
    for (int h = 0; h < H; h++) {
        float s2 = 0.0f;
        for (int c = 0; c < HD; c++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float r = ((int32_t)(rng >> 32)) * (1.0f / 2147483648.0f);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            float im = ((int32_t)(rng >> 32)) * (1.0f / 2147483648.0f);
            h_q[(h * HD + c) * 2] = r;
            h_q[(h * HD + c) * 2 + 1] = im;
            s2 += r * r + im * im;
        }
        float inv = 1.0f / sqrtf(s2);
        for (int c = 0; c < HD * 2; c++) h_q[h * HD * 2 + c] *= inv;
    }

    CUdeviceptr d_q, d_beta, d_out_fp16, d_out_sw, d_out_tmu;
    CHECK_CU(C.cuMemAlloc(&d_q, sizeof(h_q)));
    CHECK_CU(C.cuMemAlloc(&d_beta, sizeof(h_beta)));
    CHECK_CU(C.cuMemAlloc(&d_out_fp16, sizeof(h_q)));
    CHECK_CU(C.cuMemAlloc(&d_out_sw, sizeof(h_q)));
    CHECK_CU(C.cuMemAlloc(&d_out_tmu, sizeof(h_q)));
    CHECK_CU(C.cuMemcpyHtoD(d_q, h_q, sizeof(h_q)));
    CHECK_CU(C.cuMemcpyHtoD(d_beta, h_beta, sizeof(h_beta)));

    test_norm(&C,fn_enc,fn_dump,bc5_fmt,nch);
    puts("T,round,order,kernel,splits,iters,us,relL2_vs_FP16,relative_to_own_reference,absolute_vs_own_reference");
    for (int ti = 0; ti < 3; ti++) {
        int T = Ts[ti];
        size_t kv_bytes = (size_t)T * D * 4;
        size_t bc5_bytes = (size_t)(T / 4) * (D / 4) * 16;
        uint32_t *h_k = (uint32_t *)malloc(kv_bytes);
        uint32_t *h_v = (uint32_t *)malloc(kv_bytes);
        /* Build unit-norm correlated Spinor K/V with sharp attention needle at t = T/3 */
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < H; h++) {
                float kr[32], ki[32], vr[32], vi[32], ks = 0, vs = 0;
                int is_needle = (t == T / 3);
                for (int c = 0; c < HD; c++) {
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    float a = ((int32_t)(rng >> 32)) * (1.0f / 2147483648.0f);
                    rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
                    float b = ((int32_t)(rng >> 32)) * (1.0f / 2147483648.0f);
                    kr[c] = is_needle ? h_q[(h * HD + c) * 2] : a;
                    ki[c] = is_needle ? h_q[(h * HD + c) * 2 + 1] : b;
                    vr[c] = sinf(0.05f * (float)t + 0.3f * (float)c) + 0.25f * a;
                    vi[c] = cosf(0.05f * (float)t - 0.2f * (float)c) + 0.25f * b;
                    ks += kr[c] * kr[c] + ki[c] * ki[c];
                    vs += vr[c] * vr[c] + vi[c] * vi[c];
                }
                float ik = 1.0f / sqrtf(ks), iv = 1.0f / sqrtf(vs);
                for (int c = 0; c < HD; c++) {
                    h_k[(size_t)t * D + h * HD + c] = pack_vp(kr[c] * ik, ki[c] * ik);
                    h_v[(size_t)t * D + h * HD + c] = pack_vp(vr[c] * iv, vi[c] * iv);
                }
            }
        }

        CUdeviceptr d_k, d_v, d_kbc5, d_vbc5;
        CHECK_CU(C.cuMemAlloc(&d_k, kv_bytes));
        CHECK_CU(C.cuMemAlloc(&d_v, kv_bytes));
        CHECK_CU(C.cuMemAlloc(&d_kbc5, bc5_bytes));
        CHECK_CU(C.cuMemAlloc(&d_vbc5, bc5_bytes));
        CHECK_CU(C.cuMemcpyHtoD(d_k, h_k, kv_bytes));
        CHECK_CU(C.cuMemcpyHtoD(d_v, h_v, kv_bytes));

        CUDA_ARRAY3D_DESCRIPTOR ad; memset(&ad, 0, sizeof(ad));
        ad.Width = (size_t)D; ad.Height = (size_t)T; ad.Depth = 0;
        ad.Format = bc5_fmt; ad.NumChannels = (unsigned int)nch;
        CUarray arrK = NULL, arrV = NULL;
        CHECK_CU(C.cuArray3DCreate(&arrK, &ad));
        CHECK_CU(C.cuArray3DCreate(&arrV, &ad));

        CUDA_MEMCPY2D cpK, cpV;
        memset(&cpK, 0, sizeof(cpK));
        cpK.srcMemoryType = CU_MEMTYPE_DEVICE; cpK.srcDevice = d_kbc5; cpK.srcPitch = (size_t)(D / 4) * 16;
        cpK.dstMemoryType = CU_MEMTYPE_ARRAY;  cpK.dstArray = arrK;
        cpK.WidthInBytes = (size_t)(D / 4) * 16; cpK.Height = (size_t)(T / 4);
        cpV = cpK; cpV.srcDevice = d_vbc5; cpV.dstArray = arrV;

        CUDA_RESOURCE_DESC rdK, rdV; memset(&rdK, 0, sizeof(rdK));
        rdK.resType = CU_RES_TYPE_ARRAY; rdK.res.array.hArray = arrK;
        rdV = rdK; rdV.res.array.hArray = arrV;
        CUDA_TEXTURE_DESC td; memset(&td, 0, sizeof(td));
        td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = CU_TR_ADDR_CLAMP;
        td.filterMode = CU_TR_FILTER_POINT;
        CUtexObject texK = 0, texV = 0;
        CHECK_CU(C.cuTexObjectCreate(&texK, &rdK, &td, NULL));
        CHECK_CU(C.cuTexObjectCreate(&texV, &rdV, &td, NULL));

        unsigned gx = (unsigned)((D / 4 + 15) / 16), gy = (unsigned)((T / 4 + 15) / 16);
        int Td = T, Dd = D;
        void *ak_enc[4] = {&d_k, &d_kbc5, &Td, &Dd};
        void *av_enc[4] = {&d_v, &d_vbc5, &Td, &Dd};
        /* Warmup */
        CHECK_CU(C.cuLaunchKernel(fn_enc, gx, gy, 1, 16, 16, 1, 0, NULL, ak_enc, NULL));
        CHECK_CU(C.cuLaunchKernel(fn_enc, gx, gy, 1, 16, 16, 1, 0, NULL, av_enc, NULL));
        CHECK_CU(C.cuMemcpy2D(&cpK));
        CHECK_CU(C.cuMemcpy2D(&cpV));
        CHECK_CU(C.cuCtxSynchronize());


#include "time_loop.h"
        C.cuTexObjectDestroy(texK); C.cuTexObjectDestroy(texV);
        C.cuArrayDestroy(arrK); C.cuArrayDestroy(arrV);
        C.cuMemFree(d_k); C.cuMemFree(d_v); C.cuMemFree(d_kbc5); C.cuMemFree(d_vbc5);
        free(h_k); free(h_v);
    }

    C.cuMemFree(d_q); C.cuMemFree(d_beta);
    C.cuMemFree(d_out_fp16); C.cuMemFree(d_out_sw); C.cuMemFree(d_out_tmu);
    return 0;
}

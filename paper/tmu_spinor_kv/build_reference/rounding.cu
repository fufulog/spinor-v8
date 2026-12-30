extern "C" __global__ void bc5_tmu_dump(cudaTextureObject_t tex, float2 *out, int T, int D) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= D || y >= T) return;
    float4 v = tex2D<float4>(tex, (float)x + 0.5f, (float)y + 0.5f);
    out[(size_t)y * (size_t)D + (size_t)x] = make_float2(v.x, v.y);
}

extern "C" __global__ void review_midpoint(cudaTextureObject_t tex, float2 *out, int T, int D) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= D || y >= T) return;
    float4 v = tex2D<float4>(tex, (float)x + 0.5f, (float)y + 1.f);
    out[(size_t)y * (size_t)D + (size_t)x] = make_float2(v.x, v.y);
}


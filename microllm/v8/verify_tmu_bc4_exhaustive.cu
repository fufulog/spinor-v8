extern "C" __global__ void sample_bc5_exhaustive(
    cudaTextureObject_t tex_pt,
    cudaTextureObject_t tex_lin,
    float *out_pt_r, float *out_pt_g,
    float *out_lin_r, float *out_lin_g,
    int W, int H)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    float fx = (float)x + 0.5f;
    float fy = (float)y + 0.5f;
    float4 p = tex2D<float4>(tex_pt, fx, fy);
    float4 l = tex2D<float4>(tex_lin, fx, fy);
    out_pt_r[idx] = p.x;
    out_pt_g[idx] = p.y;
    out_lin_r[idx] = l.x;
    out_lin_g[idx] = l.y;
}

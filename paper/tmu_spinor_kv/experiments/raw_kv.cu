// The hot tensor-core layout, cold row order, decay vector, splits, Lazy-V
// and threshold tests are shared. Replace BC5 packing by direct FP16 writes.
VG review_store_raw(const VState *s, const VTMUDev *tmu, int base) {
    int l=blockIdx.y, pos=base+blockIdx.x, d=threadIdx.x;
    const VLayerState& st=s->layer[l];
    int row=pos%tmu->max_tok;
    VC k,v; vkv6_read(st,d>>5,pos%VR,d&31,k,v);
    ((VP*)tmu->texK[l])[row*VD+d]=mstore(k);
    ((VP*)tmu->texV[l])[row*VD+d]=mstore(v);
    if (d<VH) ((float*)tmu->G_dev)[(l*VH+d)*tmu->max_tok+row]=st.G[d][pos%VR];
}
VDI float4 review_read(cudaTextureObject_t handle,float x,float y) {
    VC a=mload(((const VP*)handle)[(int)y*VD+(int)x]);
    return make_float4(a.x,a.y,0.f,0.f);
}

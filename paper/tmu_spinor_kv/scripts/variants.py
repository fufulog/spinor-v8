"""Private ablations. Start from prepare.py output. All edits stay in the review directory."""
from pathlib import Path
out=Path(__file__).resolve().parents[1]
build=out/'build'
bc5=(build/'mip.cu').read_text().removeprefix('#define V8_TMU_MIPMAP 1\n')
assert bc5.count('tex2D<float4>')==10
cut=bc5.index('VG v6_tmu_attn_t1(')
raw=bc5[:cut]+(out/'experiments/raw_kv.cu').read_text()+bc5[cut:].replace('tex2D<float4>','review_read')
(build/'raw.cu').write_text(raw)
(build/'point.cu').write_text(bc5)
# The right-hand boundary and log M correction are unchanged. Point-sample
# twice per pair and average in software as a hardware-filter control.
mip=(build/'mip.cu').read_text()
cut=mip.index('if (coarse == 1)')
end=mip.index('#endif',cut)
assert mip[cut:end].count('tex2D<float4>')==6
sw=mip[:cut]+mip[cut:end].replace('tex2D<float4>','review_pair')+mip[end:]
cut=sw.index('VG v6_tmu_attn_t1(')
sw=sw[:cut]+'''
VDI float4 review_pair(cudaTextureObject_t handle, float x, float y) {
  float4 a=tex2D<float4>(handle,x,y-.5f);
  float4 b=tex2D<float4>(handle,x,y+.5f);
  return make_float4(.5f*(a.x+b.x),.5f*(a.y+b.y),0.f,0.f);
}
'''+sw[cut:]
(build/'swpool.cu').write_text(sw)
# Disable early break and Lazy-V while respecting the invalid-row sentinel.
# In Q4, -1e30 cannot satisfy s>-1e28. Real logits have far smaller magnitude.
import re
def dense(s):
    s=s.replace('if(pk>-1e29f && (max_dot_sc-(g_now-g_top))<(pk-18.0f)) break;', '/* always visit the next block */')
    s=s.replace('if(stop0 && stop1 && stop2 && stop3) break;', '/* always visit the next block */')
    s=re.sub(r'(s[0-3c])>pk[0-3]?-18\.0f',r'\1>-1e28f',s)
    return s
# The quality path runs dense single-query equations for all queries.
(build/'dense_mip.cu').write_text(dense((build/'batched.cu').read_text()))
engine=(build/'review_engine.h').read_text()
assert 'review_raw' not in engine
engine='static int review_raw=0;\nstatic unsigned long long review_k[12],review_v[12];\n'+engine
def at(text,mark,insert):
    assert text.count(mark)==1
    return text.replace(mark,insert+'\n'+mark)
engine=at(engine,'        CU_CHK(VTMU_API.cuArray3DCreate(&e->tmu_arrK[l], &ad));','''
        if(review_raw){
            review_k[l]=hd.texK[l]=gpu_alloc((size_t)VD*max_tok*sizeof(VP));
            review_v[l]=hd.texV[l]=gpu_alloc((size_t)VD*max_tok*sizeof(VP));
            continue;
        }''')
engine=at(engine,'        if (e->tmu_texK[l]) VTMU_API.cuTexObjectDestroy(e->tmu_texK[l]);','''
        if(review_raw){CU_CHK(G.cuMemFree(review_k[l])); CU_CHK(G.cuMemFree(review_v[l]));}''')
engine=at(engine,'        int n_quads = chunk >> 2;','''
        if(review_raw) {
            void *args[] = {&e->s, &e->tmu_dev, &pos0};
            launch_grid_s(gpu_fn(e->mod, "review_store_raw"), (unsigned)chunk, (unsigned)e->nl, VD, args, e->stream);
            e->tmu_committed += chunk;
            continue;
        }''')
(build/'review_engine.h').write_text(engine)

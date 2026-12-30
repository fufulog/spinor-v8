from pathlib import Path
out=Path(__file__).resolve().parents[1]
b=out/'build'
s=(b/'raw.cu').read_text()
s=s.replace('[row*VD+d]', '[((d>>5)*tmu->max_tok+row)*32+(d&31)]')
s=s.replace('review_read(cudaTextureObject_t handle,float x,float y)','review_read(cudaTextureObject_t handle,float x,float y,int cap)')
s=s.replace('[(int)y*VD+(int)x]', '[(((int)x>>5)*cap+(int)y)*32+((int)x&31)]')
for var in 'KV':
    s=s.replace(f'review_read(tex{var},fx,fy)',f'review_read(tex{var},fx,fy,max_tok)')
start=s.index('VG v6_tmu_attn_t1(')
end=s.index('// ZERO-SPILL Q4-batched',start)
s=s[:start]+(out/'experiments/vector_live.cu').read_text()+s[end:]
(b/'vector.cu').write_text(s)
# Give the BC5 path the same four groups of 8 lanes, order, shared split
# reduction and Lazy-V rule. Interleave lanes for spatial locality in the texture.
point=(b/'point.cu').read_text()
k=(out/'experiments/vector_live.cu').read_text()
k=k[:k.index('    const uint4 *K=')]+k[k.index('    const float beta='):]
a=k.index('        uint4 k='); end=k.index('        #pragma unroll\n        for(int off=',a)
k=k[:a]+'''        float sum=0;
        #pragma unroll
        for(int i=0;i<4;i++) {
            float4 z=tex2D<float4>((cudaTextureObject_t)tmu->texK[l],(float)(h*32+lane*4+i)+.5f,(float)at+.5f);
            sum+=dot6(q[i],make_float2(z.x,z.y));
        }
'''+k[end:]
k=k[:k.index('            uint4 v=')]+k[k.index('            float nm='):]
k=k.replace('for(int i=0;i<4;i++)a[i]=mplus(mscale(a[i],eo),mscale(mload(vfields[i]),en));','''for(int i=0;i<4;i++){
                float4 z=tex2D<float4>((cudaTextureObject_t)tmu->texV[l],(float)(h*32+lane*4+i)+.5f,(float)at+.5f);
                a[i]=mplus(mscale(a[i],eo),mscale(make_float2(z.x,z.y),en));
            }''')
for name,schedule in [('texvec',k.replace('lane*4+i','i*8+lane')),('texrow',k)]:
    (b/(name+'.cu')).write_text(point[:point.index('VG v6_tmu_attn_t1(')]+schedule+point[point.index('// ZERO-SPILL Q4-batched'):])
# Quality-only parallel evaluation of individual T1 queries, checked against
# single-query traces. Keep the shipping Q4 prefill for all timed runs.
for tag in ('texvec','vector'):
    x=(b/(tag+'.cu')).read_text()
    t=x[x.index('VG v6_tmu_attn_t1('):x.index('// ZERO-SPILL Q4-batched')]
    t=t.replace('v6_tmu_attn_t1(', 'review_batch(')
    t=t.replace('const int pos=s->pos,', 'const int u=blockIdx.y, pos=s->pos+u,')
    assert 'u=blockIdx.y' in t
    for field in ('agg','maxs','den','rotq'):
        t=t.replace('b->'+field+'[0]', 'b->'+field+'[u]')
    (b/(tag+'_batch.cu')).write_text(x+'\n'+t)

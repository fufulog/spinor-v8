
// Read the actual cold texture, even for rows still in the hot ring. This
// lets the session test for aliasing or overwrites across multiple turns.
VG session_read(const VTMUDev *cache, int at, float *out) {
    int l=blockIdx.x, d=threadIdx.x;
    float x=d+0.5f, y=at+0.5f;
    float4 k=v8_kv_fetch((cudaTextureObject_t)cache->texK[l],x,y);
    float4 v=v8_kv_fetch((cudaTextureObject_t)cache->texV[l],x,y);
    float *row=out+l*(4*VD+VH);
    row[4*d]=k.x; row[4*d+1]=k.y;
    row[4*d+2]=v.x; row[4*d+3]=v.y;
    if(d<VH) row[4*VD+d]=((const float*)cache->G_dev)[(l*VH+d)*cache->max_tok+at];
}

// An opt-in second read from an earlier byte range. The original hot and
// cold attention remain active. For the extra read rotate Q, never the
// stored K, as if the selected range ended immediately before anchor.
// Rebase cumulative decay over the same gap. The values are unchanged.
VG session_focus(const VWeights *w,const VState *s,VBuf *b,
                 const VTMUDev *cache,int l,int T) {
    const VFocus f=cache->focus;
    if(f.end<=f.begin) return;
    int h=blockIdx.x,t=blockIdx.y,c=threadIdx.x&31,r=threadIdx.x>>5;
    int pos=s->pos+t, d=32*h+c;
    const VLayer& layer=w->layer[l];
    const float *g=(const float*)cache->G_dev+((size_t)l*VH+h)*cache->max_tok;
    const float *hot=s->layer[l].G[h];
    float prev=pos-f.anchor<VW ? hot[(f.anchor-1)%VR] : g[f.anchor-1];
    float now=hot[pos%VR]-prev;
    float end=g[f.end-1];
    double sn,cs;
    sincos((double)layer.omega[d]*(f.anchor-f.end),&sn,&cs);
    VC q=mult6(mload(b->rotq[t][d]),make_float2((float)cs,(float)sn));
    float pk=-1e30f, den=0;
    VC acc=zero6();
    for(int j=f.begin+r;j<f.end;j+=8) {
        float4 k=v8_kv_fetch((cudaTextureObject_t)cache->texK[l],d+0.5f,j+0.5f);
        float4 v=v8_kv_fetch((cudaTextureObject_t)cache->texV[l],d+0.5f,j+0.5f);
        float score=layer.beta[h]*warp_sum32(q.x*k.x+q.y*k.y)-(end-g[j]+now)+f.bias;
        float top=fmaxf(pk,score), a=__expf(pk-top), u=__expf(score-top);
        den=fmaf(den,a,u);
        acc=mplus(mscale(acc,a),mscale(make_float2(v.x,v.y),u));
        pk=top;
    }
    __shared__ float m[8], z[8];
    __shared__ VC partial[8][32];
    if(!c){m[r]=pk; z[r]=den;}
    partial[r][c]=acc;
    __syncthreads();
    if(!r) {
        // Add the extra attention partition to split zero. No KV writes.
        float base=b->maxs[t][h][VS], top=base;
        for(int i=0;i<8;i++) top=fmaxf(top,m[i]);
        float a=__expf(base-top);
        den=b->den[t][h][VS]*a;
        acc=mscale(b->agg[t][h][VS][c],a);
        for(int i=0;i<8;i++) {
            float u=__expf(m[i]-top);
            den=fmaf(z[i],u,den);
            acc=mplus(acc,mscale(partial[i][c],u));
        }
        if(!c){b->maxs[t][h][VS]=top; b->den[t][h][VS]=den;}
        b->agg[t][h][VS][c]=acc;
    }
}

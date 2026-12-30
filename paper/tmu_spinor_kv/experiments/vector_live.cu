// Eight contiguous lanes make a row. Each lane reads 4 complex pairs.
// Lane subgroups 0..3 cover the four keys of the original quad, newest first.
// A warp prefix-max reproduces the original Lazy-V decision for each row.
VG v6_tmu_attn_t1(const VWeights *w,const VState *s,VBuf *b,const VTMUDev *tmu,int l,int T) {
    const int h=blockIdx.x/VTMU_SPLITS, sp=blockIdx.x%VTMU_SPLITS;
    const int tid=threadIdx.x,warp=tid>>5, c=tid&31, group=tid>>3, row=c>>3, lane=c&7;
    const int pos=s->pos, hi=pos-VW, lo=max(0,pos-tmu->horizon+1);
    if(hi<lo) {
        if(warp==0){
            if(c==0){b->maxs[0][h][VS+sp]=-1e30f;b->den[0][h][VS+sp]=0.f;}
            b->agg[0][h][VS+sp][c]=zero6();
        }
        return;
    }
    const int cap=tmu->max_tok, mask=cap-1;
    const float *G=(const float *)tmu->G_dev+(l*VH+h)*cap;
    const uint4 *K=(const uint4*)tmu->texK[l]+h*cap*8;
    const uint4 *V=(const uint4*)tmu->texV[l]+h*cap*8;
    const float beta=w->layer[l].beta[h], ub=1.10f*fabsf(beta), now=s->layer[l].G[h][pos%VR];
    VC q[4], a[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        q[i]=mload(b->rotq[0][h*32+lane*4+i]);
        a[i]=zero6();
    }
    float pk=-1e30f, m=-1e30f, den=0.f;
    for(int z=(hi>>2)-(sp*8+warp);z>=(lo>>2);z-=8*VTMU_SPLITS){
        int j0=z<<2, top=min(j0+3,hi);
        if(pk>-1e29f && (ub-(now-G[top&mask]))<(pk-18.f))break;
        int j=j0+3-row, at=j&mask;
        uint4 k=K[at*8+lane];
        VP fields[4]={k.x,k.y,k.z,k.w};
        float sum=0;
        #pragma unroll
        for(int i=0;i<4;i++)sum+=dot6(q[i],mload(fields[i]));
        #pragma unroll
        for(int off=4;off;off>>=1)sum+=__shfl_xor_sync(0xffffffffu,sum,off,8);
        float score=(j>=lo && j<=hi)?beta*sum-(now-G[at]):-1e30f;
        float u=fmaxf(pk,score);
        u=fmaxf(u,__shfl_up_sync(0xffffffffu,u,8));
        u=fmaxf(u,__shfl_up_sync(0xffffffffu,u,16));
        float before=__shfl_up_sync(0xffffffffu,u,8);
        if(row==0)before=pk;
        pk=__shfl_sync(0xffffffffu,u,31);
        if(score>before-18.f){
            uint4 v=V[at*8+lane];
            VP vfields[4]={v.x,v.y,v.z,v.w};
            float nm=fmaxf(m,score), eo=(m>-1e29f)?__expf(m-nm):0.f, en=__expf(score-nm);
            den=fmaf(den,eo,en); m=nm;
            #pragma unroll
            for(int i=0;i<4;i++)a[i]=mplus(mscale(a[i],eo),mscale(mload(vfields[i]),en));
        }
    }
    __shared__ float mx[32],dn[32],wp[8],wd[8];
    __shared__ VC tmp[32][32],wa[8][32];
    #pragma unroll
    for(int i=0;i<4;i++)tmp[group][lane*4+i]=a[i];
    if(!lane){mx[group]=m;dn[group]=den;}
    __syncthreads();
    float ps=0;
    VC vs=zero6();
    #pragma unroll
    for(int i=0;i<4;i++){
        int g=warp*4+i;
        float t=__expf(mx[g]-pk);
        ps+=t*dn[g]; vs=mplus(vs,mscale(tmp[g][c],t));
    }
    if(!c){wp[warp]=pk;wd[warp]=ps;}
    wa[warp][c]=vs;
    __syncthreads();
    if(!warp){
        float fp=wp[0],fd=0.f;
        #pragma unroll
        for(int j=1;j<8;j++)fp=fmaxf(fp,wp[j]);
        VC v=zero6();
        #pragma unroll
        for(int j=0;j<8;j++){
            float z=__expf(wp[j]-fp);
            fd+=z*wd[j]; v=mplus(v,mscale(wa[j][c],z));
        }
        if(c==0){b->maxs[0][h][VS+sp]=fp;b->den[0][h][VS+sp]=fd;}
        b->agg[0][h][VS+sp][c]=v;
    }
}

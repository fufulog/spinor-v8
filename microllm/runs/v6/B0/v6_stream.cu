
// V6, prefix-causal single-stream inference. The same packed weights,
// tensor-core dot products and reduction order serve T=1 and T<=16.
#define VDI __device__ __forceinline__
#define VG extern "C" __global__ void
VDI VC zero6(){return make_float2(0,0);}
VDI VC mult6(VC a, VC b){return mmac(a,b,zero6());}
VDI float norm6(VC a){return a.x*a.x+a.y*a.y;}
VDI float dot6(VC a,VC b){return a.x*b.x+a.y*b.y;}
VDI VC unit6(VC a){return mscale(a,rsqrtf(warp_sum32(norm6(a))+EPS));}
VDI VC z46(VC a,unsigned h) {
    int n=(h>>28)&3;
    VC z=n&1?make_float2(-a.y,a.x):a;
    return (n&2)?make_float2(-z.x,-z.y):z;
}
VG v6_sizes(unsigned long long *out) {
    out[0]=sizeof(VWeights);out[1]=sizeof(VLayer);out[2]=sizeof(VState);out[3]=sizeof(VBuf);
    out[4]=sizeof(VRec);out[5]=sizeof(VMemory);
}
VG v6_ng(const VWeights *w,VState *s,VBuf *b) {
    int t=blockIdx.x,i=threadIdx.x,pos=s->pos;
    __shared__ unsigned hashes[14];
    if(i==0)s->history[(pos+t)&63]=b->tokens[t];
    if(i<14) {
        int n=2+i/2;
        unsigned h=((i&1)?0x811c9dc5u^0x5bd1e995u:2166136261u)^(n*0x9e3779b9u);
        unsigned p=(i&1)?0x27d4eb2du:16777619u;
        #pragma unroll
        for(int k=0;k<8;k++)if(k<n) {
            int j=t-k;
            unsigned v=(pos+j<0)?256u:(j<0?s->history[(pos+j)&63]:b->tokens[j]);
            h=(h^v)*p;
        }
        h=(h^(h>>16))*0x85ebca6bu;
        hashes[i]=h^(h>>13);
    }
    __syncthreads();
    VC z=zero6();
    #pragma unroll
    for(int j=0;j<7;j++){
        unsigned a=hashes[2*j],c=hashes[2*j+1];
        VC x=z46(mload(w->table[a&262143][i]),a);
        VC y=z46(mload(w->table[c&262143][i]),c);
        z=mmac(w->amp[j],mplus(x,y),z);
    }
    b->ng[t][i]=mstore(z);
}

// An m16n8k16 A fragment holds [Wr,-Wi] for 16 complex outputs and
// eight inputs. Adjacent B columns are [xr,xi] and [xi,-xr]. This reuses
// the same A across both complex components without real-block expansion.
VDI void v6_mma(uint4 a,unsigned x,unsigned y,float4& d) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}
VDI unsigned vi6(unsigned z){return ((z>>16)|(z<<16))^0x80000000u;}
enum {NG6,QKV6,O6,UP6,DOWN6,LM6};
template<int OP,int K6,int S6,int NT> VDI void vmatrix(const VWeights *w,VState *s,VBuf *b,int l,int T) {
    constexpr int reps=K6/(8*S6);
    const VLayer& f=w->layer[l];
    const VP *m=OP==NG6?w->wng:OP==QKV6?f.wqkv:OP==O6?f.wo:OP==UP6?f.wu:OP==DOWN6?f.wd:w->whead;
    int tx=threadIdx.x, part=tx>>5, lane=tx&31,row=lane>>2, sub=lane&3;
    const uint4 *mp=(const uint4*)m+((blockIdx.x*S6+part)*reps*32+lane);
    int t0=blockIdx.y*4*NT;
    float4 z[NT];
    #pragma unroll
    for(int a=0;a<NT;a++)z[a]=make_float4(0,0,0,0);
    #pragma unroll
    for(int i=0;i<reps;i++) {
        uint4 mat=mp[i*32];
        int k=8*(part*reps+i)+sub;
        #pragma unroll
        for(int a=0;a<NT;a++) {
            int t=min(T-1,t0+a*4+row/2);
            const VP *x=OP==NG6?b->ng[t]:b->x[t];
            unsigned v=x[k],u=x[k+4];
            if(row&1){v=vi6(v);u=vi6(u);}
            v6_mma(mat,v,u,z[a]);
        }
    }
    __shared__ float4 temp[NT][S6][32];
    #pragma unroll
    for(int a=0;a<NT;a++)temp[a][part][lane]=z[a];
    __syncthreads();
    if(part>=NT)return;
    int t=t0+4*part+sub;
    if(t>=T)return;
    float4 tot=temp[part][0][lane];
    #pragma unroll
    for(int i=1;i<S6;i++){
        float4 v=temp[part][i][lane];
        tot.x+=v.x;tot.y+=v.y;tot.z+=v.z;tot.w+=v.w;
    }
    #pragma unroll
    for(int j=0;j<2;j++) {
        int d=16*blockIdx.x+row+j*8;
        VC y=j?make_float2(tot.z,tot.w):make_float2(tot.x,tot.y);
        if(OP==NG6)b->ngproj[t][d]=y;
        if(OP==QKV6){
            b->qkv[t][d]=y;
            if(d>=VD && d<2*VD)s->layer[l].lag[(s->pos+t)&31][d-VD]=y;
        }
        if(OP==O6 || OP==DOWN6)b->mid[t][d]=y;
        if(OP==UP6)b->glu[t][d]=y;
        if(OP==LM6)b->logits[t][d]=y.x;
    }
}
#define V6_MAT(MET,NAME,K,S) \
 VG v6_##NAME(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,1>(w,s,b,l,T);} \
 VG v6_##NAME##_batch(const VWeights *w,VState *s,VBuf *b,int l,int T) {vmatrix<MET,K,S,4>(w,s,b,l,T);}
V6_MAT(NG6,ngmat,64,4)
V6_MAT(QKV6,qkv,256,4)
V6_MAT(O6,wo,256,8)
V6_MAT(UP6,up,256,4)
V6_MAT(DOWN6,down,448,8)
V6_MAT(LM6,head,256,8)

VDI float vsum(volatile float *scratch,float val) {
    int d=threadIdx.x;float z=warp_sum32(val);
    if(!(d&31))scratch[d>>5]=z;
    __syncthreads();
    float v=d<8?scratch[d]:0;
    if(d<32)v=warp_sum32(v);
    __syncthreads();
    if(!d)scratch[0]=v;
    __syncthreads();
    float ret=scratch[0];__syncthreads();return ret;
}
VDI VC gate6(VC x,VC y,float bias,float *scratch) {
    float z=vsum(scratch,dot6(x,y));
    return mplus(x,mscale(y,sigmoidf_dev(z*(1.0f/16)+bias)));
}
VDI VC read6(VC a,VC b,const VDirac& p){
    return mplus(mult6(a,p.read[0]),mult6(b,p.read[1]));
}
VDI void mix6(VC& a,VC& b,VC output,const VDirac& p) {
    VC x=mmac(output,p.v[0],mplus(mult6(a,p.u[0]),mult6(b,p.u[1])));
    b=mmac(output,p.v[1],mplus(mult6(a,p.u[2]),mult6(b,p.u[3])));
    a=x;
}
template<int P> VDI VC conv6(const VSub& f,const VLayerState& st,VC a,int pos,int d){
    VC c=mult6(a,f.conv[0][d]);
    #pragma unroll
    for(int j=1;j<(P?4:8);j++) {
        if(pos>=j)c=mmac(f.conv[j][d],st.conv[P][(pos-j)&31][d],c);
    }
    VC p=mult6(a,c),q=mouter(a,c,zero6());
    return mmac(f.b[d],q,mmac(f.a[d],p,c));
}
template<int P,int SINGLE> VDI void vnorm(const VWeights *w,VState *s,VBuf *b,int l) {
    int t=blockIdx.x,d=threadIdx.x,pos=s->pos+t;
    __shared__ float scratch[8];
    VC left,right;
    if(!P && !l) {
        int tok=b->tokens[t];
        left=gate6(mload(w->emb[tok][d]),b->ngproj[t][d],w->ngbias[0],scratch);
        right=mscale(left,0.5f);
    } else {
        left=b->left[t][d];right=b->right[t][d];
        mix6(left,right,b->mid[t][d],w->layer[P?l:l-1].part[1-P].mix);
        if(!P && l==1)left=gate6(left,b->ngproj[t][VD+d],w->ngbias[1],scratch);
    }
    if(!P && l==VL) {
        VC a=mmac(w->depth[VL],mplus(left,right),b->depth[t][d]);
        float ir=rsqrtf(vsum(scratch,norm6(a))*(1.0f/VD)+EPS);
        VC z=gate6(mscale(a,w->norm[d]*ir),b->ngproj[t][VD*2+d],w->ngbias[2],scratch);
        b->psi[t][d]=z;
        s->key[pos&63][d]=unit6(z);
        if(!s->policy)b->x[t][d]=mstore(z);
        return;
    }
    b->left[t][d]=left;b->right[t][d]=right;
    const VSub& f=w->layer[l].part[P];
    VC x=read6(left,right,f.mix);
    if(!P)b->depth[t][d]=mmac(w->depth[l],x,l?b->depth[t][d]:zero6());
    float ir=rsqrtf(vsum(scratch,norm6(x))*(1.0f/VD)+EPS);
    VC z=mscale(x,ir*f.norm[d]);
    s->layer[l].conv[P][pos&31][d]=z;
    if(SINGLE)b->x[t][d]=mstore(conv6<P>(f,s->layer[l],z,pos,d));
}
template<int P> VDI void vconv(const VWeights *w,VState *s,VBuf *b,int l) {
    int t=blockIdx.x,d=threadIdx.x,pos=s->pos+t;
    const VLayerState& st=s->layer[l];
    b->x[t][d]=mstore(conv6<P>(w->layer[l].part[P],st,st.conv[P][pos&31][d],pos,d));
}
#define V6_NORM(N,P) \
VG v6_norm##N(const VWeights *w,VState *s,VBuf *b,int l) {vnorm<P,0>(w,s,b,l);} \
VG v6_normconv##N(const VWeights *w,VState *s,VBuf *b,int l) {vnorm<P,1>(w,s,b,l);} \
VG v6_conv##N(const VWeights *w,VState *s,VBuf *b,int l) {vconv<P>(w,s,b,l);}
V6_NORM(0,0)
V6_NORM(1,1)
VG v6_glu(VBuf *b) {
    int t=blockIdx.x,d=threadIdx.x;
    VC u=b->glu[t][d],v=b->glu[t][d+VF];
    b->x[t][d]=pack_u32_f16(u.x*sigmoidf_dev(u.x)*v.x,u.y*sigmoidf_dev(u.y)*v.y);
}

VG v6_prep(const VWeights* w,VState *s,VBuf *b,int l) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x,d=32*h+c;
    int pos=s->pos+t,off=t*VD+d;
    VRec& a=b->rec[l];
    VLayerState& st=s->layer[l];
    const VLayer& f=w->layer[l];
    VC q=b->qkv[t][d],k=b->qkv[t][d+VD],v=b->qkv[t][d+2*VD];
    #pragma unroll
    for(int i=1;i<=3;i++)if(pos>=i)k=mplus(k,mult6(f.shift[i-1][d],st.lag[(pos-i)&31][d]));
    if(l)v=mplus(mscale(v,1-f.vlam),mscale(b->v0[t][d],f.vlam));
    else b->v0[t][d]=v;
    q=unit6(q);k=unit6(k);v=unit6(v);
    q=unit6(mscale(q,__powf(norm6(q)+SHARP_EPS,f.qsh[h])));
    k=unit6(mscale(k,__powf(norm6(k)+SHARP_EPS,f.ksh[h])));
    VC pole=f.pole[d];
    VC z=mplus(q,mscale(pole,-warp_sum32(dot6(pole,q))));
    float th=f.geo[h]*sqrtf(warp_sum32(norm6(z))+1e-7f),sn,cs;
    __sincosf(th,&sn,&cs);
    VC psi=mplus(mscale(pole,cs),mscale(z,f.geo[h]*(th<1e-3f?1-th*th*(1.0f/6):sn/th)));
    a.pr[off]=psi.x;a.pi[off]=psi.y;
    a.qr[off]=q.x;a.qi[off]=q.y;
    a.kr[off]=k.x;a.ki[off]=k.y;
    a.vr[off]=v.x;a.vi[off]=v.y;
    __sincosf(f.omega[d]*pos,&sn,&cs);
    VC rot=make_float2(cs,-sn);
    b->query[t][d]=mult6(rot,q);
    st.kv[h][pos%VR][c]=make_uint2(mstore(mult6(rot,k)),mstore(v));
    if(c==0){
        a.ctrl[t*VH+h]=sigmoidf_dev(b->qkv[t][3*VD+h].x+f.ctrl[h]);
        float g=s->pos?st.G[h][(s->pos-1)%VR]:0;
        for(int j=0;j<=t;j++)g+=0.05f*softplusf(b->qkv[j][3*VD+VH+h].x+f.dgb[h]);
        st.G[h][pos%VR]=g;
    }
}

// Eight independent pieces per head. Only real keys already seen at this
// position are visible. The denominator includes one zero-valued sink.
VG v6_local(const VWeights* w,const VState *s,VBuf *b,int l) {
    int t=blockIdx.x/VS,p=blockIdx.x%VS,h=blockIdx.y,c=threadIdx.x&31,r=threadIdx.x>>5;
    int pos=s->pos+t;
    const VLayerState& st=s->layer[l];
    const VLayer& f=w->layer[l];
    VC q=b->query[t][h*32+c];
    float beta=f.beta[h],curr=st.G[h][pos%VR];
    float peak=(p==0 && r==0)?f.sink[h]:-1e30f;
    float den=(p==0 && r==0)?1:0;
    VC a=zero6();
    constexpr int WARP_ROWS=VW/(8*VS);
    #pragma unroll 4
    for(int i=0;i<WARP_ROWS;i++) {
        int age=i*8*VS+p*8+r,j=pos-age;
        if(j>=0){
            VKV kv=st.kv[h][j%VR][c];
            VC key=mload(kv.x),val=mload(kv.y);
            float v=beta*warp_sum32(dot6(q,key))-(curr-st.G[h][j%VR]);
            float next=fmaxf(peak,v),a0=__expf(peak-next),a1=__expf(v-next);
            a=mplus(mscale(a,a0),mscale(val,a1));den=fmaf(den,a0,a1);peak=next;
        }
    }
    __shared__ VC tmp[8][32];
    __shared__ float m[8],z[8];
    tmp[r][c]=a;
    if(c==0){m[r]=peak;z[r]=den;}
    __syncthreads();
    if(r)return;
    #pragma unroll
    for(int i=1;i<8;i++)peak=fmaxf(peak,m[i]);
    a=zero6();den=0;
    #pragma unroll
    for(int i=0;i<8;i++) {
        float v=__expf(m[i]-peak);
        den=fmaf(v,z[i],den);
        a=mplus(a,mscale(tmp[i][c],v));
    }
    if(!c){b->maxs[t][h][p]=peak;b->den[t][h][p]=den;}
    b->agg[t][h][p][c]=a;
}
VG v6_reduce(const VWeights *w,VBuf *b,int l) {
    int t=blockIdx.x,h=blockIdx.y,c=threadIdx.x,d=h*32+c,j=t*VD+d;
    float peak=-1e30f,den=0;
    VC y=zero6();
    #pragma unroll
    for(int i=0;i<VS;i++)peak=fmaxf(peak,b->maxs[t][h][i]);
    #pragma unroll
    for(int i=0;i<VS;i++){
        float v=__expf(b->maxs[t][h][i]-peak);
        y=mplus(y,mscale(b->agg[t][h][i][c],v));
        den=fmaf(v,b->den[t][h][i],den);
    }
    y=mplus(mscale(y,w->layer[l].gain[h]/den),make_float2(b->oR[j]+b->eR[j],b->oI[j]+b->eI[j]));
    b->x[t][d]=mstore(mscale(y,w->layer[l].hn[d]*rsqrtf(warp_sum32(norm6(y))*(1.0f/32)+EPS)));
}

// Main memory, including staging for a draft that crosses a write boundary.
// policy 1 is live. policy 2 freezes a loaded map. policy 0 mutes the path.
VG v6_init_mem(const VWeights *w,VState *s,int policy){
    int h=blockIdx.x,i=threadIdx.x;
    VMemory& m=s->memory[0];
    if(!h && !i){s->pos=0;s->bank=0;s->policy=policy;s->count=0;}
    float inv=__fdiv_rn(1.0f,lambda_h(w->rl[h]));
    m.P[h][i]=pack_u32_f16(policy<10 && i%33==0?inv:0,0);
    m.A[h][i]=0;
}
VDI int first_boundary(int pos){return pos?(-pos)&15:16;}
VG v6_memory(const VWeights *w,VState *s,VBuf *b,int T) {
    if(!s->policy)return;
    int h=blockIdx.x,tid=threadIdx.x,r=tid/8,k=(tid&7)*4;
    int boundary=s->policy==1?first_boundary(s->pos):16;
    int bank=s->bank;
    __shared__ RlsScratch sm;
    float2 P[4],A[4];
    #pragma unroll
    for(int i=0;i<4;i++){
        A[i]=mload(s->memory[bank].A[h][tid*4+i]);
        if(boundary<T)P[i]=mload(s->memory[bank].P[h][tid*4+i]);
    }
    for(int t=0;t<T;t++) {
        int p=s->pos+t;
        if(t==boundary) {
            for(int j=p-16;j<p;j++) {
                if(tid<32)sm.p[tid]=s->key[j&63][h*32+tid];
                int v=s->history[(j+1)&63];
                __syncthreads();
                rls_write(P,A,sm,mload(w->emb[v][h*32+r]));
            }
            #pragma unroll
            for(int i=0;i<4;i++) {
                VP v=mstore(A[i]);
                s->memory[1-bank].A[h][tid*4+i]=v;
                s->memory[1-bank].P[h][tid*4+i]=mstore(P[i]);
                A[i]=mload(v);
            }
        }
        if(tid<32)sm.p[tid]=s->key[p&63][h*32+tid];
        __syncthreads();
        VC y=mdot4(A,sm.p);
        if(!k)b->x[t][h*32+r]=mstore(mplus(b->psi[t][h*32+r],mscale(y,w->alpha[h])));
        __syncthreads();
    }
}

// Control solver. For 10+K the two arrays instead store additive G and B.
// Each correction sees the same strictly causal block and the same learned
// gain as RLS. Finish the next bank before any thread enters the read graph.
VG v6_stage_gb(const VWeights *w,VState *s,VBuf *b,int T) {
    int n=first_boundary(s->pos);
    if(n>=T)return;
    int h=blockIdx.x,tid=threadIdx.x,k=(tid&7)*4,r=tid/8;
    const VMemory& src=s->memory[s->bank];VMemory& dst=s->memory[1-s->bank];
    VC G[4],B[4];
    #pragma unroll
    for(int i=0;i<4;i++){G[i]=mload(src.P[h][4*tid+i]);B[i]=mload(src.A[h][4*tid+i]);}
    for(int j=s->pos+n-16;j<s->pos+n;j++){
        int v=s->history[(j+1)&63];
        VC a=s->key[j&63][h*32+r],u=mload(w->emb[v][h*32+r]);
        #pragma unroll
        for(int i=0;i<4;i++){
            VC f=s->key[j&63][h*32+k+i];
            G[i]=mouter(a,f,G[i]);B[i]=mouter(u,f,B[i]);
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++){dst.P[h][4*tid+i]=mstore(G[i]);dst.A[h][4*tid+i]=mstore(B[i]);}
}
VG v6_pcg(const VWeights *w,VState *s,VBuf *b,int T){
    int h=blockIdx.x,t=blockIdx.y,i=threadIdx.x,d=h*32+i;
    const VMemory& m=s->memory[t>=first_boundary(s->pos)?1-s->bank:s->bank];
    __shared__ float sr[32],si[32],xr[32],xi[32];
    if(i<32){VC p=s->key[(s->pos+t)&63][d];sr[i]=p.x;si[i]=p.y;}
    __syncthreads();
    float err;
    ridge_pcg_head_256(&m.P[0][0],&m.A[0][0],h,lambda_h(w->rl[h]),s->policy-10,0,sr,si,xr,xi,&err);
    if(i<32)b->x[t][d]=mstore(mplus(b->psi[t][d],mscale(make_float2(xr[i],xi[i]),w->alpha[h])));
}

// Greedy ties go to the lowest byte. 'spec' reserves tokens[0] as the last
// observed input, hence every transaction consumes at least one position.
VG v6_argmax(VBuf *b) {
    int t=blockIdx.x,i=threadIdx.x,lane=i&31,r=i>>5,idx=i;
    float v=b->logits[t][i];
    __shared__ int ids[8];__shared__ float sc[8];
    #pragma unroll
    for(int d=16;d;d>>=1) {
        float x=__shfl_xor_sync(0xffffffff,v,d);
        int j=__shfl_xor_sync(0xffffffff,idx,d);
        if(x>v || (x==v && j<idx)){idx=j;v=x;}
    }
    if(!lane){sc[r]=v;ids[r]=idx;}
    __syncthreads();
    if(!i) {
        #pragma unroll
        for(int j=1;j<8;j++)if(sc[j]>v || (sc[j]==v && ids[j]<idx)){idx=ids[j];v=sc[j];}
        b->answers[t]=idx;
    }
}
VG v6_advance(VState *s,VBuf *b,int T,int spec){
    int n=T;
    if(spec)for(int j=1;j<T;j++)if(b->answers[j-1]!=b->tokens[j]){n=j;break;}
    if((s->policy==1 || s->policy>=10) && first_boundary(s->pos)<n){s->bank=1-s->bank;s->count+=16;}
    if(b->mailbox) {
        int *m=(int*)b->mailbox;
        for(int j=0;j<n;j++)m[j]=b->answers[j];
        m[VT]=n;
    }
    for(int j=0;j<n;j++)b->generated[(s->pos+j)&1023]=(unsigned char)b->answers[j];
    s->pos+=n;
    b->accepted=n;
    b->tokens[0]=b->answers[n-1];
}

// Optional diagnostic. No nodes or storage in production graphs.
VG v6_stamp(unsigned long long *arr,int rep,int idx){
    unsigned long long clk;
    asm volatile("mov.u64 %0, %%globaltimer;": "=l"(clk));
    arr[(arr[0]%rep)*32+32+idx]=clk;
    if(idx==31)arr[0]++;
}

/* Layout ablation only. All arms use the local CPU proxy and the same ideal BC4
   palette. The 128-point row control uses independent random signs. It does
   not run ESE code or model its hardware-specific interpolation. */
#define REVIEW_LAYOUT_INCLUDE 1
#include "codec.c"
#undef main
enum {N=SEQ_T*D};
static uint32_t rng=20261229;
static uint32_t draw(void) {
    rng=rng*1664525u+1013904223u;
    return rng;
}
static float pre[128],post[128];
static int perm[64];
static void initialize(void) {
    for(int i=0;i<128;i++){
        pre[i]=draw()>>31 ? 1.f : -1.f;
        post[i]=draw()>>31 ? 1.f : -1.f;
    }
    for(int i=0;i<64;i++)perm[i]=i;
    for(int i=63;i>0;i--){
        int j=(int)(((uint64_t)draw()*(i+1))>>32);
        int swap=perm[i];perm[i]=perm[j];perm[j]=swap;
    }
}
/* Every pairing permutation is undone after the codec, before attention. */
static int index_at(int mode,int j) {
    if(mode==0)return j;
    if(mode==1)return (j&1)?(j+8)%64:j; /* move the imaginary planes by one tile */
    if(mode==2)return j/2+32*(j&1); /* [re0,re1], [re2,re3], ..., [im0,im1], ... */
    return perm[j];
}
static void permute_layout(const C *x,C *y,int mode,int undo){
    int used[64]={0};
    for(int j=0;j<64;j++)used[index_at(mode,j)]++;
    for(int j=0;j<64;j++)assert(used[j]==1);
    for(int h=0;h<N;h+=HD){
        float a[64],b[64];
        for(int j=0;j<HD;j++){a[2*j]=x[h+j].r;a[2*j+1]=x[h+j].i;}
        for(int j=0;j<64;j++){
            int k=index_at(mode,j);
            if(undo)b[k]=a[j]; else b[j]=a[k];
        }
        for(int j=0;j<HD;j++)y[h+j]=(C){b[2*j],b[2*j+1]};
    }
}
static void temporal(const C *src,C *dst,C *tmp,int mode){
    permute_layout(src,tmp,mode,0);
    codec_bc5_layoutA(tmp,tmp,SEQ_T,1.f,0);
    permute_layout(tmp,dst,mode,1);
}
static void orthogonal(float *x,int invert){
    for(int i=0;i<128;i++)x[i]*=invert?post[i]:pre[i];
    for(int k=1;k<128;k*=2){
        for(int i=0;i<128;i++)if(!(i&k)){
            float a=x[i],b=x[i+k];
            x[i]=a+b;x[i+k]=a-b;
        }
    }
    for(int i=0;i<128;i++)x[i]*=(invert?pre[i]:post[i])/sqrtf(128.f);
}
static void rows(const C *src,C *dst,int scaled,int mix){
    for(int t=0;t<N;t+=64){ /* contiguous 128-scalar group */
        float a[128];
        for(int j=0;j<64;j++){
            a[2*j]=src[t+j].r; a[2*j+1]=src[t+j].i;
        }
        if(mix)orthogonal(a,0);
        float factor=1;
        if(scaled){
            float peak=0;
            for(int j=0;j<128;j++)peak=fmaxf(peak,fabsf(a[j]));
            factor=fp16_rt(peak);
            assert(factor>0);
        }
        for(int j=0;j<128;j++)a[j]/=factor;
        for(int j=0;j<128;j+=16){
            BC4S encoded=bc4s_encode(a+j);
            bc4s_decode(encoded,a+j);
        }
        for(int j=0;j<128;j++)a[j]*=factor;
        if(mix)orthogonal(a,1);
        for(int j=0;j<64;j++)dst[t+j]=(C){a[2*j],a[2*j+1]};
    }
}
/* Reorder four adjacent 4x4 tiles as 128 scalars. Keep the same set of
   samples in each BC4 plane as temporal() when no transform is selected. */
static void temporal_scaled(const C *src,C *dst,C *tmp,int scaled,int mix){
    int off=0;
    for(int t=0;t<SEQ_T;t+=4)for(int c=0;c<D;c+=4){
        for(int i=0;i<16;i++){
            C z=src[(t+i/4)*D+c+i%4];
            if(i%2==0){tmp[off+i/2].r=z.r;tmp[off+8+i/2].r=z.i;}
            else {tmp[off+i/2].i=z.r;tmp[off+8+i/2].i=z.i;}
        }
        off+=16;
    }
    assert(off==N);
    rows(tmp,tmp,scaled,mix);
    off=0;
    for(int t=0;t<SEQ_T;t+=4)for(int c=0;c<D;c+=4){
        for(int i=0;i<16;i++){
            C a=tmp[off+i/2],b=tmp[off+8+i/2];
            dst[(t+i/4)*D+c+i%4]=i%2?(C){a.i,b.i}:(C){a.r,b.r};
        }
        off+=16;
    }
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    initialize();
    float z[128];
    for(int i=0;i<128;i++)z[i]=i/128.f;
    orthogonal(z,0);orthogonal(z,1);
    for(int i=0;i<128;i++)assert(fabsf(z[i]-i/128.f)<1e-6f);
    C *buf=calloc(9*N,sizeof(C));assert(buf);
    C *q=buf,*kp=q+N,*k=kp+N,*v=k+N,*kh=v+N,*vh=kh+N,*ka=vh+N,*va=ka+N,*tmp=va+N;
    float omega[D],beta[H],ga[H];
    assert(!compute_real_l0_kv("../../../microllm/runs/v8/pretrain_12l_27m/v8_base_8k.bin",
        argv[1],SEQ_T,q,kp,k,v,omega,beta,ga));
    codec_bc5_layoutA(k,ka,SEQ_T,1,0);
    codec_bc5_layoutA(v,va,SEQ_T,1,0);
    const char *name[]={"temporal","unpaired","adjacent","permuted","row","row_scaled","row_scaled_fwht","q3_32x1","q3_4x8","temporal_scaled","temporal_scaled_fwht"};
    temporal_scaled(k,kh,tmp,0,0);temporal_scaled(v,vh,tmp,0,0);
    assert(!memcmp(kh,ka,N*sizeof(C))&&!memcmp(vh,va,N*sizeof(C)));
    for(int a=0;a<11;a++){
        if(a<4){temporal(k,kh,tmp,a);temporal(v,vh,tmp,a);}
        else if(a<7){rows(k,kh,a>=5,a==6);rows(v,vh,a>=5,a==6);}
        else if(a>=9){temporal_scaled(k,kh,tmp,1,a==10);temporal_scaled(v,vh,tmp,1,a==10);}
        else {int nt=a==7?32:4;g32(k,kh,nt,32/nt);g32(v,vh,nt,32/nt);}
        int same=!memcmp(kh,ka,N*sizeof(C))&&!memcmp(vh,va,N*sizeof(C));
        assert(same==(a<2));
        EvalRes r=eval_attention(SEQ_T,q,k,v,kh,vh,beta);
        printf("%s,%d,%d,%.10f,%.10f,%.10f,%.10f\n",name[a],a==5||a==6||a>=9?66:64,same,
            r.k_cos,r.v_cos,r.logit_rmse,r.out_rel_l2);
    }
    free(buf);
    return 0;
}

/* CPU-only controls at the same effective bit rate, using the original proxy. */
#define main proxy_main
#include "test_bc5_spinor_codec.c"
#undef main
#include <assert.h>
static void g32(const C *x,C *y,int nt,int nc) {
    assert(nt*nc==32 && SEQ_T%nt==0 && HD%nc==0);
    for(int p=0;p<SEQ_T;p+=nt) for(int c=0;c<D;c+=nc) {
        float r[32],i[32],a[32],b[32];
        for(int j=0;j<32;j++){
            C z=x[(p+j/nc)*D+c+j%nc]; r[j]=z.r;i[j]=z.i;
        }
        q3_roundtrip(r,a,32);q3_roundtrip(i,b,32);
        for(int j=0;j<32;j++)y[(p+j/nc)*D+c+j%nc]=(C){a[j],b[j]};
    }
}
static float uniform(float x,float scale){
    long n=lrintf(x*scale);
    if(n< -7) n=-7;
    if(n>7)n=7;
    return n/scale;
}
static void fixed4(const C *x,C *y,float scale){
    for(int i=0;i<SEQ_T*D;i++)y[i]=(C){uniform(x[i].r,scale),uniform(x[i].i,scale)};
}
#ifndef REVIEW_LAYOUT_INCLUDE
int main(void){
    C *buf=calloc(6*SEQ_T*D,sizeof(C)); assert(buf);
    C *q=buf,*kp=q+SEQ_T*D,*k=kp+SEQ_T*D,*v=k+SEQ_T*D,*kh=v+SEQ_T*D,*vh=kh+SEQ_T*D;
    float om[D],beta[H],ga[H];
    assert(!compute_real_l0_kv("../../../microllm/runs/v8/pretrain_12l_27m/v8_base_8k.bin",
        "../../../microllm/data/blood_test.bin",SEQ_T,q,kp,k,v,om,beta,ga));
    codec_q3_clue3(kp,v,kh,vh,SEQ_T,om);
    print_row("original asymmetric Q3",56,eval_attention(SEQ_T,q,k,v,kh,vh,beta));
    codec_bc5_layoutA(k,kh,SEQ_T,1,0);codec_bc5_layoutA(v,vh,SEQ_T,1,0);
    print_row("original BC5-A",64,eval_attention(SEQ_T,q,k,v,kh,vh,beta));
    for(int nt=1;nt<=32;nt*=2){
        g32(k,kh,nt,32/nt);g32(v,vh,nt,32/nt);
        char label[32];(void)snprintf(label,sizeof label,"Q3 FP16 endpoints %dt x %dc",nt,32/nt);
        print_row(label,64,eval_attention(SEQ_T,q,k,v,kh,vh,beta));
    }
    for(int scale=12;scale<=24;scale+=4){
        fixed4(k,kh,scale);fixed4(v,vh,scale);
        char label[32];(void)snprintf(label,sizeof label,"signed int4 static step 1/%d",scale);
        print_row(label,64,eval_attention(SEQ_T,q,k,v,kh,vh,beta));
    }
    for(int t=0;t<4;t++) for(int j=0;j<D;j++){
        float z=t==1?-.125f:t==2?(j%4==0?.25f:0.f):.125f;
        k[t*D+j]=(C){z,z};
    }
    codec_bc5_layoutA(k,kh,4,1,0);
    for(int t=0;t<4;t++){
        double norm=0,outnorm=0,prod=0;
        for(int c=0;c<HD;c++){
            C a=k[t*D+c],b=kh[t*D+c];
            norm+=a.r*a.r+a.i*a.i;outnorm+=b.r*b.r+b.i*b.i;prod+=(b.r+b.i)/8.;
        }
        printf("t=%d norm=%.8f decoded=%.8f dot=%.8f\n",t,sqrt(norm),sqrt(outnorm),prod);
        assert(norm==1.);
        if(!t)assert(prod>1.1);
    }
    free(buf);return 0;
}
#endif

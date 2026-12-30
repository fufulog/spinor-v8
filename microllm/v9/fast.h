// CPU training only. Transpose each dense projection once per optimizer
// step. SIMD over outputs, in the original reduction order. Pin which
// complex product is the fused addend to keep GCC 16 rounding consistent.
static const float *dense9_weights;
static float *dense9_t;
static void transpose9(const float *p,size_t off,int out,int in){
    for(int i=0;i<in;i+=8) for(int o=0;o<out;o+=8)
        for(int l=0;l<8;l++)for(int k=0;k<8;k++)
            dense9_t[off+(i+l)*out+o+k]=p[off+(o+k)*in+i+l];
}
static void prepare9(const VLayout *m,const float *p){
    dense9_weights=p;
    if(!dense9_t){dense9_t=malloc(m->n_params*sizeof(float));assert(dense9_t);}
    for(int l=0;l<VNL;l++){
        const typeof(m->L[0]) *w=m->L+l;
        const size_t offsets[14]={w->wqr,w->wqi,w->wkr,w->wki,w->wvr,w->wvi,w->wor,w->woi,
            w->w1r,w->w1i,w->w2r,w->w2i,w->w3r,w->w3i};
        for(int j=0;j<14;j++)
            transpose9(p,offsets[j],j>=8&&j<12?VF:VD,j>=12?VF:VD);
    }
}
static void unprepare9(void){free(dense9_t);dense9_t=NULL;dense9_weights=NULL;}
static inline void wide_fwd9(const float *restrict a,const float *restrict b,
                  const float *restrict xr,const float *restrict xi,
                  float *restrict r,float *restrict i,int O,int I){
    const float *wr=dense9_t+(a-dense9_weights),*wi=dense9_t+(b-dense9_weights);
    for(int o=0;o<O;o+=8){
        float yr[8]={0},yi[8]={0};
        for(int k=0;k<I;k++){
            const float *ar=wr+k*O+o,*ai=wi+k*O+o;
            #pragma omp simd
            for(int j=0;j<8;j++){
                yr[j]+=fmaf(ar[j],xr[k],-ai[j]*xi[k]);
                yi[j]+=fmaf(ai[j],xr[k], ar[j]*xi[k]);
            }
        }
        memcpy(r+o,yr,sizeof yr);memcpy(i+o,yi,sizeof yi);
    }
}

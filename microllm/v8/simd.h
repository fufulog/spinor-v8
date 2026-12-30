#pragma once
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <assert.h>
static inline void flip(float *w,int out,int in){
    size_t n=(size_t)out*in;float *tmp=malloc(n*4);assert(tmp);
    for(int i=0;i<in;i++)for(int o=0;o<out;o++)tmp[i*out+o]=w[o*in+i];
    memcpy(w,tmp,n*4);free(tmp);
}
static inline void stream_linear(const float *restrict wr,const float *restrict wi,
                                const float *restrict xr,const float *restrict xi,
                                float *restrict yr,float *restrict yi,int O,int I){
    // Block the output dimension, preserving the reference reduction order.
    assert(!(O%8));
    for(int o=0;o<O;o+=8){
        float r[8]={0},u[8]={0};
        for(int i=0;i<I;i++){
            const float *a=wr+i*O+o,*b=wi+i*O+o;
            #pragma omp simd
            for(int j=0;j<8;j++){
                r[j]+=a[j]*xr[i]-b[j]*xi[i];
                u[j]+=a[j]*xi[i]+b[j]*xr[i];
            }
        }
        memcpy(yr+o,r,sizeof r);memcpy(yi+o,u,sizeof u);
    }
}
static inline void stream_norm(const float *xr,const float *xi,const float *w,float *r,float *i,int D){
    float s=0;
    for(int j=0;j<D;j++)s+=xr[j]*xr[j]+xi[j]*xi[j];
    float inv=1.f/sqrtf(s*(1.f/D)+1e-6f);
    for(int j=0;j<D;j++){r[j]=xr[j]*inv*w[j];i[j]=xi[j]*inv*w[j];}
}

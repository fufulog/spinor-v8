#include "linref.h"
#include "simd.h"
#include <stdio.h>
static __attribute__((noinline)) void baseline(float *a,float*b,float*x,float*y,float*r,float*i){lin_fwd(a,b,x,y,r,i,64,64);}
static __attribute__((noinline)) void optimized(float *a,float*b,float*x,float*y,float*r,float*i){stream_linear(a,b,x,y,r,i,64,64);}
int main(){int n=0,nr=0;for(int j=0;j<8;j++){float a[4096],b[4096],x[64],y[64],r[64],i[64],s[64],t[64];for(int k=0;k<4096;k++){a[k]=(float)rand()/RAND_MAX-0.5f;b[k]=(float)rand()/RAND_MAX-0.5f;}for(int l=0;l<64;l++){x[l]=a[l];y[l]=b[l];}baseline(a,b,x,y,r,i);for (int m=0;m<64;m++){s[m]=t[m]=0.;for(int l=0;l<64;l++){float u=a[m*64+l],v=b[m*64+l];s[m]+=fmaf(u,x[l],-v*y[l]);t[m]+=fmaf(v,x[l],u*y[l]);}}for(int k=0;k<64;k++)n+=(r[k]!=s[k]),nr+=i[k]!=t[k];}printf("diff %d / 512, imag=%d\n",n,nr);}

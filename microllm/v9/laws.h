// Alternative reset maps. Original Spin(4) rotations, feature readout, weights
// and optimization order are shared. The law is selected before entering OpenMP.
#pragma once
#include <string.h>
#include <assert.h>
#include <math.h>
enum Law { NORMALIZED, AFFINE, BOOST };
static enum Law law;
static const char *const law_name[] = {"norm", "mean", "boost"};
static inline float dot4(const float *a, const float *b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]+a[3]*b[3];
}
// A boost acting on the future null ray [x:1]. sinh(eta)=exp(gamma).
// Normalize its spatial part to remove floating point drift.
static inline float boost_coeff(float r, float d, float *c, float *deriv) {
    const float a = r/(1.f-r);
    const float C = sqrtf(1.f+a*a);
    *c = a*a/(C+1.f);
    *deriv = a + a*a*d/C;  // d (sinh eta + (cosh eta-1)d) / d gamma
    return a + *c*d;
}

static inline void reset9(const float x[4], const float u[4], float r, float y[4], float *invn) {
    float w[4];
    if (law == BOOST) {
        float c, db;
        float b = boost_coeff(r,dot4(x,u),&c,&db);
        for (int k=0;k<4;k++) w[k]=x[k]+b*u[k];
    } else {
        for (int k=0;k<4;k++) w[k]=(1.f-r)*x[k]+r*u[k];
    }
    if (law == AFFINE) {
        *invn = 1.f;
        memcpy(y,w,4*sizeof(float));
    } else vnorm_fwd(w,y,4,invn);
}

// x = left * previous * conj(right), u = normalized anchor. Returns
// derivatives w.r.t. x, u and the raw gate logit (including sigmoid).
static inline float adjoint9(const float x[4], const float u[4], float r, const float y[4],
                             float invn, const float dy[4], float dx[4], float du[4]) {
    float dw[4]={0};
    if (law == AFFINE) memcpy(dw,dy,sizeof dw);
    else vnorm_bwd(y,invn,dy,dw,4);
    if (law == BOOST) {
        float c, db;
        float b=boost_coeff(r,dot4(x,u),&c,&db), gb=dot4(dw,u);
        for(int j=0;j<4;j++){
            dx[j]=dw[j]+c*gb*u[j];
            du[j]=b*dw[j]+c*gb*x[j];
        }
        return gb*db;
    }
    float dr=0;
    for(int j=0;j<4;j++){
        dr += dw[j]*(u[j]-x[j]);
        du[j] = dw[j]*r;
        dx[j] = dw[j]*(1.f-r);
    }
    return dr*r*(1.f-r);
}

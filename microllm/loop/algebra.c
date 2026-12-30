// Independent numerical check of the chunk identity derived for M3's
// two-sided overwrite. This is a reference calculation, no speed claim.
// Rows called "bra" are already conjugated. No rotor inverse is used.
#include <complex.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#ifdef SINGLE
typedef float Real;
#else
typedef double Real;
#endif
#ifdef SINGLE
typedef float complex Z;
#else
typedef double complex Z;
#endif
enum { D=32,N=64 };
typedef Z Vec[D],Mat[D][D],Block[N][N];
static Real gate[N];
static Mat R[N],seed_state;
static Vec v[N],k[N],q[N];
static uint32_t rng=7649;
static Real rd(void) {
    rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;
    return (Real)(rng/4294967296.-.5);
}
static void unit(Vec x) {
    double norm=0;
    for(int i=0;i<D;i++){x[i]=rd()+I*rd();norm+=creal(conj(x[i])*x[i]);}
    for(int i=0;i<D;i++) x[i]/=sqrt(norm);
}
static Z mul(const Vec a,const Vec b) {
    Z z=0;for(int i=0;i<D;i++) z+=a[i]*b[i];return z;
}
static Z inner(const Vec a,const Vec b) {
    Z z=0;for(int i=0;i<D;i++) z+=conj(a[i])*b[i];return z;
}
static void axpy(Vec x,Z c,const Vec y){for(int i=0;i<D;i++) x[i]+=c*y[i];}
static void apply(const Mat m,Vec x) {
    Vec y;
    for(int i=0;i<D;i++) y[i]=mul(m[i],x);
    memcpy(x,y,sizeof y);
}
static void random_case(int mode) {
    for(int i=0;i<D;i++)for(int j=0;j<D;j++)
        seed_state[i][j]=mode==0?0:(rd()+I*rd())/(Real)D;
    for(int t=0;t<N;t++) {
        unit(v[t]);unit(k[t]);unit(q[t]);
        if(mode==3 && t) {memcpy(k[t],k[0],sizeof(Vec));memcpy(v[t],v[0],sizeof(Vec));}
        gate[t]=mode==0?(t&1):mode==3?.5f:rd()+.5f;
        memset(R[t],0,sizeof(Mat));
        for(int i=0;i<D;i+=2) {
            Real a=(Real)(mode<2?0:rd()),b=(Real)(mode<2?0:rd());
            Z x=(Real)cos(a)*cexp(I*b),y=(Real)sin(a);
            Real h=(Real)(mode<2?1:.99);
            R[t][i][i]=h*x;R[t][i][i+1]=h*y;
            R[t][i+1][i]=-h*conj(y);R[t][i+1][i+1]=h*conj(x);
        }
    }
}
// Literal reference: (1-g) A + g (v k* + (I-vv*) A (I-kk*)).
static void sequential(Vec y[N],Z c[N]) {
    Mat m,a,left;
    memcpy(m,seed_state,sizeof m);
    for(int t=0;t<N;t++) {
        Vec ak={0};
        for(int i=0;i<D;i++) {
            for(int j=0;j<D;j++) {
                a[i][j]=0;
                for(int d=0;d<D;d++) a[i][j]+=m[i][d]*R[t][d][j];
            }
            ak[i]=mul(a[i],k[t]);
        }
        Real g=gate[t];
        c[t]=g+g*(1-g)*inner(v[t],ak);
        for(int j=0;j<D;j++) {
            Z dot=0;
            for(int i=0;i<D;i++) dot+=conj(v[t][i])*a[i][j];
            for(int i=0;i<D;i++) left[i][j]=a[i][j]-v[t][i]*dot;
        }
        for(int i=0;i<D;i++) {
            Z dot=mul(left[i],k[t]);
            for(int j=0;j<D;j++) m[i][j]=(1-g)*a[i][j]+
                g*(v[t][i]*conj(k[t][j])+left[i][j]-dot*conj(k[t][j]));
            y[t][i]=mul(m[i],q[t]);
        }
    }
}
// Build strictly lower interaction matrices and solve three triangular
// systems. Never materialize a sequence of D x D memory states here.
static void chunk(Vec out[N],Z coeff[N]) {
    Block gl={0},gr={0},hl={0},hr={0},f={0};
    Vec bra[N],w[N],u[N];
    for(int t=0;t<N;t++) {
        memcpy(w[t],k[t],sizeof(Vec));memcpy(u[t],q[t],sizeof(Vec));
        for(int i=0;i<D;i++) bra[t][i]=conj(v[t][i]);
        f[t][t]=inner(k[t],q[t]);
        for(int j=t-1;j>=-1;j--) {
            apply(R[j+1],w[t]);apply(R[j+1],u[t]);
            if(j<0) break;
            gl[t][j]=inner(v[t],v[j]);gr[t][j]=inner(k[j],w[t]);
            f[t][j]=inner(k[j],u[t]);
        }
    }
    for(int t=0;t<N;t++) {
        for(int j=0;j<t;j++) {
            Z l=gl[t][j],r=gr[t][j];
            for(int s=j+1;s<t;s++) {
                l-=gl[t][s]*gate[s]*hl[s][j];
                r-=gr[t][s]*gate[s]*hr[s][j];
            }
            hl[t][j]=l;hr[t][j]=r;
            axpy(bra[t],-gl[t][j]*gate[j],bra[j]);
            axpy(w[t],-gr[t][j]*gate[j],w[j]);
        }
    }
    for(int t=0;t<N;t++) {
        Vec z;memcpy(z,w[t],sizeof(Vec));apply(seed_state,z);
        Z a=mul(bra[t],z);
        for(int j=0;j<t;j++) a+=hl[t][j]*hr[t][j]*coeff[j];
        coeff[t]=gate[t]+gate[t]*(1-gate[t])*a;
    }
    // Each output row now depends only on solved arrays. Replace q by
    // basis vectors to obtain columns of a checkpoint at any boundary.
    for(int t=0;t<N;t++) {
        for(int j=0;j<=t;j++) axpy(u[t],-f[t][j]*gate[j],w[j]);
        apply(seed_state,u[t]);
        memcpy(out[t],u[t],sizeof(Vec));
        Z h[N]={0};
        for(int j=0;j<=t;j++) {
            Z r=f[t][j];
            for(int s=j+1;s<=t;s++) r-=f[t][s]*gate[s]*hr[s][j];
            h[j]=coeff[j]*r;
        }
        for(int j=0;j<=t;j++) {
            Z a=mul(bra[j],u[t]);
            for(int i=0;i<j;i++) a+=hl[j][i]*h[i];
            axpy(out[t],h[j]-gate[j]*a,v[j]);
        }
    }
}
#ifndef CHECK_REAL
int main(void) {
    double err=0,ec=0;
    for(int i=0;i<48;i++) {
        Vec a[N],b[N];Z c[N],d[N];
        random_case(i%4);
        sequential(a,c);chunk(b,d);
        for(int t=0;t<N;t++) {
            if(!isfinite(cabs(c[t]-d[t]))) return 1;
            ec=fmax(ec,cabs(c[t]-d[t]));
            for(int j=0;j<D;j++) {
                if(!isfinite(cabs(a[t][j]-b[t][j]))) return 1;
                err=fmax(err,cabs(a[t][j]-b[t][j]));
            }
        }
    }
    printf("fp%zu: 48 blocks, length %d, width %d, max |delta c| %.9g, max |delta y| %.9g\n",
            8*sizeof(Real),N,D,ec,err);
    return fmax(ec,err)>(sizeof(Real)==4?2.e-5:1.e-11);
}
#else
#include "head.h"
static Z cx(const float a[2]) {return (Real)a[0]+I*(Real)a[1];}
static void largest(double *value,double x) {
    if(!isfinite(x)) {fprintf(stderr,"nonfinite head check\n");exit(1);}
    *value=fmax(*value,x);
}
void check_head(const HeadExample *h,double *ec,double *ey,double *egpu) {
    for(int i=0;i<D;i++) for(int j=0;j<D;j++) seed_state[i][j]=cx(h->initial[i][j]);
    memset(R,0,sizeof R);
    for(int t=0;t<N;t++) {
        gate[t]=h->gate[t];
        for(int i=0;i<D;i++) {
            v[t][i]=cx(h->values[t][i]);k[t][i]=cx(h->keys[t][i]);q[t][i]=cx(h->queries[t][i]);
            for(int j=0;j<2;j++) R[t][i][(i&~1)+j]=cx(h->rotor[i/2][i%2][j]);
        }
    }
    Vec a[N],b[N];Z c[N],d[N];
    sequential(a,c);chunk(b,d);
    for(int t=0;t<N;t++) {
        largest(ec,cabs(c[t]-d[t]));
        for(int i=0;i<D;i++) {
            largest(ey,cabs(a[t][i]-b[t][i]));
            largest(egpu,cabs(b[t][i]-cx(h->outputs[t][i])));
        }
    }
}
#endif

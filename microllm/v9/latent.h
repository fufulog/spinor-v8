// Copy as a latent cause of each target. The smoothed responsibility is
// an analytic multiplier of the parent's per-position cross-entropy gradient.
#pragma once
#include "cursor_fit.h"
#include "ring.h"

typedef struct {
    double p,R,X,h,r,s;
} Event9;
enum Loss9 {UNMODIFIED, FIXED, STOP_GRAD, PILOT};
#ifdef JOINT9
static enum Loss9 objective9;
#endif
static Rates training_rates;

static double forward9(Event9 *a,int n,double *pred){
    double s=0,loss=0;
    for(int t=0;t<n;t++){
        Event9 *u=a+t;
        u->s=s;
        double q=filter9(&s,(Prob9){u->h,u->r},u->p,u->R,u->X);
        if(pred)pred[t]=q;
        loss-=log(q);
    }
    return loss;
}
static void smooth9(const Event9 *a,int n,double *gamma,int detach){
    double F=1,C=1;
    for(int t=n-1;t>=0;t--){
        const Event9 *u=a+t;
        double U=u->r*u->X;
        double copy=(u->R-U)*F+U*C;
        double base=(1-u->h)*u->p*F;
        double fresh=base+u->h*copy;
        double Z=agreed(fresh,copy,u->s);
        assert(Z>0 && isfinite(Z));
        gamma[t]=(1-u->s)*base/Z;
        assert(gamma[t]>=0 && gamma[t]<=1.0000001);
        if(!detach){F=fresh/Z;C=copy/Z;}
    }
}
// Input to this function contains only current and earlier observations.
// The label is used to form the likelihood of the already-defined offer.
static inline Event9 training_event(const uint8_t *x,int width,int t,int y,double p){
    Offers a;
    ring_offers(&a,x,width,t+1);
    Prob9 v=rates_for(&training_rates,bucket_for(&a));
    // The final extension probability is irrelevant to the likelihood.
    double mass=a.count?a.w[y]/a.total:0;
    return (Event9){p,mass,mass,v.h,v.r,0};
}

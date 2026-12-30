#include "latent.h"
enum {N=9};
static double sum,parent[N];
static void enumerate(const Event9 *a,int t,int live,int bits,double prob){
    if(t==N){
        sum+=prob;
        for(int i=0;i<N;i++)if((bits>>i)&1)parent[i]+=prob;
        return;
    }
    const Event9 *x=a+t;
    double w=live?1.:x->h;
    if(!live)enumerate(a,t+1,0,bits|(1<<t),prob*(1-w)*x->p);
    double U=x->X*x->r;
    if(U>0)enumerate(a,t+1,1,bits,prob*w*U);
    if(x->R>U)enumerate(a,t+1,0,bits,prob*w*(x->R-U));
}
static uint64_t z=970119;
static double next(void){
    z=z*6364136223846793005ULL+1;
    return .01+.98*((z>>11)*0x1p-53);
}
int main(void){
    double fd=0,delta=0,maxgap=0;int total=0;
    for(int k=0;k<200;k++){
        Event9 a[N];double q[N],g[N],naive[N];
        for(int i=0;i<N;i++){
            double r=(k+i)%5==0?0:next();
            a[i]=(Event9){next(),r,i%2?r:r*next(),next(),next(),0};
        }
        double loss=forward9(a,N,q);
        smooth9(a,N,g,0);smooth9(a,N,naive,1);
        sum=0;memset(parent,0,sizeof parent);enumerate(a,0,0,0,1.);
        assert(fabs(loss+log(sum))<1e-12);
        for(int i=0;i<N;i++){
            delta=fmax(delta,fabs(g[i]-parent[i]/sum));
            maxgap=fmax(maxgap,fabs(g[i]-naive[i]));
            const double eps=1e-5,p=a[i].p;
            // Perturb binary parent logit for the observed label.
            a[i].p=logistic9(log(p/(1-p))+eps);double hi=forward9(a,N,NULL);
            a[i].p=logistic9(log(p/(1-p))-eps);double lo=forward9(a,N,NULL);
            a[i].p=p;
            fd=fmax(fd,fabs((hi-lo)/(2*eps)-g[i]*(p-1)));
            total++;
            Event9 b[N];memcpy(b,a,sizeof b);
            for(int j=i+1;j<N;j++)b[j]=(Event9){next(),0,0,.2,.9,0};
            double pred[N];forward9(b,N,pred);
            assert(!memcmp(pred,q,(i+1)*sizeof(double)));
        }
    }
    printf("positions=%d max_path_error=%.4g max_gradient_error=%.4g max_detached_gap=%.5g\n",total,delta,fd,maxgap);
    assert(delta<1e-12 && fd<1e-8 && maxgap>.1);
}

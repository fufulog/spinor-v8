// A parameter-matched independent oscillator at each square. Every input comes from
// that square's token, coordinates and two provided incidence counts. There are
// no edge identities or shared state after encoding. The local linear skip is identical.
#define batch original_port_batch
#include "astra4_port.cpp"
#undef batch
namespace {
struct Osc{V u,v;};
inline void localpack(const Graph&G,const Record&r,int w,const float*p,float*g,int s,int n,
                      float*z,float dloss){
    V accum[MAXLOOP]{};
    for(int i=0;i<64;i++){
        int a=G.in[0][i],b=G.in[1][i];
        int key=a>=3&&b>=3?11:a>=3?9:b>=3?10:a+3*b;
        int t=r.token[i],pos=((t-1)*64+i)*w,degree=(768+12*t+key)*w;
        int dest=(924+i)*w,det=(988+t)*w;
        V x=(t?load(p+pos):V{})+load(p+degree)+load(p+dest);
        V q=fill(1.f)/_mm256_sqrt_ps(1.f+x*x),a0=.5f*x*q;
        V invd=fill(1.f)/(1.f+float(s)*a0*a0);
        V rotor=2.f*invd-1.f,rho=2.f*a0*invd;
        V u=fill(1),v{};
        for(int k=0;k<n;k++){
            V un=rotor*u-float(s)*rho*v;
            V vn=rotor*v+rho*u;
            V f=fill(1.f)/_mm256_sqrt_ps(un*un+vn*vn);
            u=f*un;v=f*vn;
            if(!g)accum[k]+=load(p+det)*(v*v/(1.f+v*v));
        }
        if(g){
            V hold=v*v;
            add(g+det,dloss*(hold/(1.f+hold)));
            V din=fill(2*dloss*n)*load(p+det)*(u*v)*(1.f-float(1-s)*hold)*q*q*q*invd/sq(1.f+hold);
            if(t)add(g+pos,din);
            add(g+degree,din);add(g+dest,din);
        }
    }
    if(!g)for(int i=0;i<n;i++)z[i]+=sum(accum[i]);
}
}
extern "C" double batch(const Record*data,const int*ids,int n,const float*w,float*dw,int width,
                       int sigma,int coin,int loops,int counts,float* all,float*err,float*raw){
    if(coin!=5)return original_port_batch(data,ids,n,w,dw,width,sigma,coin,loops,counts,all,err,raw);
    if(dw)std::memset(dw,0,(LOCAL+width*ROWS)*sizeof(float));
    double loss=0.;
    for(int i=0;i<n;i++){
        auto&r=data[ids[i]];Graph G(r,counts,0);
        float z[MAXLOOP];double base=0;for(int j=0;j<G.nf;j++)base+=w[G.feature[j]];
        std::fill(z,z+loops,base);
        for(int c=0;c<width;c+=8)localpack(G,r,width,w+LOCAL+c,nullptr,sigma,loops,z,0);
        if(all)std::copy(z,z+loops,all+i*loops);
        if(dw){
            double x=z[loops-1],y=1./(1+std::exp(-r.cp/400.));
            loss+=std::max(x,0.)-x*y+std::log1p(std::exp(-std::abs(x)));
            float dz=float((1./(1.+std::exp(-x))-y)/n);
            for(int j=0;j<G.nf;j++)dw[G.feature[j]]+=dz;
            for(int c=0;c<width;c+=8)localpack(G,r,width,w+LOCAL+c,dw+LOCAL+c,sigma,loops,z,dz);
        }
    }
    return loss/n;
}

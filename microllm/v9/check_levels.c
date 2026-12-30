// Independent location enumeration for mixed-source all-depth inference.
// Includes tied, overlapping, all-equal and terminal symbols. No imported
// text. Source width matches the real compiled archive.
#include "online.h"
enum {NS=3,N=NS*129,ALL=N+129};
static uint8_t txt[N];
static uint32_t z=88331;
static uint32_t rand9(void){z=z*1664525U+1013904223U;return z;}
static double unit9(void){return (.5+rand9())*0x1p-32;}
static int before9(const void *a,const void *b){
    int i=*(int*)a,j=*(int*)b,l=i%129,m=j%129;
    for(int d=1;d<=l&&d<=m;d++)if(txt[i-d]!=txt[j-d])return (int)txt[i-d]-txt[j-d];
    return l==m?i-j:l-m;
}
static Index9 synth9(void){
    Index9 a={.rows=NS,.n=N,.b=calloc(N+NS,1),.rank=calloc(1,sizeof *a.rank)};
    assert(a.b&&a.rank);a.tail=a.b+N;
    int order[N];for(int i=0;i<N;i++)order[i]=i;
    qsort(order,N,sizeof(int),before9);
    int term=0,count[256]={0};
    for(int i=0;i<N;i++){
        int k=order[i];
        if(k%129==128)a.tail[term++]=txt[k];else a.b[i]=txt[k];
        count[a.b[i]]++;
    }
    for(int i=1;i<256;i++)a.c[i]=a.c[i-1]+count[i-1];
    return a;
}
static double worst,merr,gerr,graderr;
static long steps,merged,ends,groups;
static void compare9(const uint8_t *x,const Index9 *p,Scheme9 s,const Param9 *r){
    Example9 e=example9(x,p,s);
    Flow9 *path=calloc(e.n+1,sizeof *path);
    double prob[128],fast[128],pp[128][256];
    for(int t=0;t<128;t++){
        double z=0;
        for(int j=0;j<256;j++){pp[t][j]=unit9()+(j<6?35.:.1);z+=pp[t][j];}
        for(int j=0;j<256;j++)pp[t][j]/=z;
        prob[t]=pp[t][x[t+1]];
    }
    flow9(&e,prob,r,path,fast,NULL);
    Intervals9 state={0};Memory9 m={0};Read9 buf;
    // Dense path state indexed by current requested depth and every
    // possible source byte. Depth is resolved to its greatest representative
    // at the next emission using only explicit, independently computed LCPs.
    double (*past)[ALL]=calloc(129,sizeof *past),(*future)[ALL]=calloc(129,sizeof *future);
    assert(past&&future);
    double fresh=1;
    for(int t=0;t<128;t++){
        intervals_push9(p,&state,x[t]);
        begin_read9(&buf,&m,r);
        visit9(p,&state,x,t+1,s,accumulate9,&buf);
        finish_read9(&buf,pp[t]);
        double q[256]={0},left=fresh;
        int y=x[t+1];memset(future,0,129*sizeof *future);
        int count=0;
        for(int which=0;which<2;which++){
            int b=which^s.first;
            if(!s.support[b])continue;
            const uint8_t *a=b?txt:x;
            int size=b?N:t+1,offset=b?0:N,lcp[N]={0},levels[129]={0};
            for(int j=0;j<size;j++){
                int d=0;
                while(d<=t&&d<(b?j%129:j)&&a[j-1-d]==x[t-d])d++;
                lcp[j]=d;levels[d]++;
            }
            int hi=0;
            for(int d=128;d>0;d--)if(levels[d]){
                int lo=d;
                while(lo>1 && !levels[lo-1])lo--;
                int hist[256]={0},n=0;
                for(int j=0;j<size;j++)if(lcp[j]>=d){hist[a[j]]++;n++;}
                int top=0,distinct=0;
                for(int j=0;j<256;j++){distinct+=hist[j]>0;if(hist[j]>hist[top])top=j;}
                if(b==LIVE&&s.support[b]==MAXIMUM){
                    int peak=0,h[256]={0};top=0;
                    for(int j=size-1;j>=0;j--)if(lcp[j]==d && ++h[a[j]]>peak){top=a[j];peak=h[a[j]];}
                }
                int k=fresh9(d,top,distinct);
                double draw=left*r->g[b].h[k]/n;
                left*=1.-r->g[b].h[k];
                double first=-1;
                for(int j=0;j<size;j++)if(lcp[j]>=d){
                    double w=draw;
                    for(int l=lo;l<=d;l++)w+=past[l][offset+j];
                    if(first<0)first=w;
                    assert(fabs(w-first)<2e-12);
                    q[a[j]]+=w;
                    if(y==a[j]&&w>0){
                        if(b&&j%129==128)ends++;
                        else if(d<128)future[d+1][offset+j+1]+=w*r->g[b].r[k>>1];
                    }
                }
                ++hi;++count;
                if(s.support[b]==MAXIMUM)break;
            }
            groups+=hi;
        }
        assert(count==buf.n && count==e.times[t].n);
        double sum=0;
        for(int k=0;k<256;k++){
            q[k]+=left*pp[t][k];sum+=buf.q[k];
            worst=fmax(worst,fabs(q[k]-buf.q[k]));
        }
        merr=fmax(merr,fabs(sum-1.));
        gerr=fmax(gerr,fabs(q[y]-fast[t]));
        remember9(&buf,y,pp[t][y],&m);
        double next=0;int active=0;
        for(int d=1;d<=128;d++)for(int b=0;b<2;b++){
            double v=0;
            for(int j=b?0:N;j<(b?N:ALL);j++){
                past[d][j]=future[d][j]/q[y];v+=past[d][j];
            }
            active+=v>0;next+=v;
        }
        fresh=1.-next;
        if(active>m.n)merged++;
        steps++;
        if(t<127){
            double total=0;
            for(int i=0;i<m.n;i++)total+=m.a[i].s;
            gerr=fmax(gerr,fabs(next-total));
        }
    }
    Grad9 g={0};double credit[128];
    backward9(&e,prob,r,path,&g,credit);
    double eps=2e-5;
    for(int b=0;b<2;b++)for(int i=0;i<FRESH9+HOLD9;i++){
        int h=i<FRESH9,k=h?i:i-FRESH9;
        double yes=h?g.yes.g[b].h[k]:g.yes.g[b].r[k],no=h?g.no.g[b].h[k]:g.no.g[b].r[k];
        Param9 a=*r;
        double *u=h?&a.g[b].h[k]:&a.g[b].r[k],v=*u;
        if(yes+no==0)continue;
        double theta=log(v/(1.-v));
        *u=logistic9(theta+eps);double plus=flow9(&e,prob,&a,NULL,NULL,NULL);
        *u=logistic9(theta-eps);double minus=flow9(&e,prob,&a,NULL,NULL,NULL);
        graderr=fmax(graderr,fabs((plus-minus)/(2*eps)+yes-v*(yes+no)));
    }
    for(int t=0;t<128;t+=5){
        double v=prob[t];
        prob[t]=v*exp(eps);double plus=flow9(&e,prob,r,NULL,NULL,NULL);
        prob[t]=v*exp(-eps);double minus=flow9(&e,prob,r,NULL,NULL,NULL);
        prob[t]=v;
        graderr=fmax(graderr,fabs((plus-minus)/(2*eps)+credit[t]));
    }
    free(path);free(e.edge);free(past);free(future);
}
int main(void){
    for(int u=0;u<52;u++){
        int width=1+u%9;
        for(int j=0;j<N;j++)txt[j]=1+rand9()%width;
        uint8_t x[129];for(int k=0;k<129;k++)x[k]=u%3==0?txt[k+129]:1+rand9()%width;
        Index9 p=synth9();
        Param9 r;
        for(int b=0;b<2;b++){
            for(int i=0;i<FRESH9;i++)r.g[b].h[i]=.02+unit9()*.43;
            for(int i=0;i<HOLD9;i++)r.g[b].r[i]=.05+unit9()*.9;
        }
        compare9(x,&p,(Scheme9){{EVERY,EVERY},u%2},&r);
        compare9(x,&p,(Scheme9){{MAXIMUM,MAXIMUM},u%2},&r);
        compare9(x,&p,(Scheme9){{u%2?EVERY:ABSENT,EVERY},u%2},&r);
        fm_free(&p);
    }
    printf("sites=%ld symbols=%ld classes=%ld merged=%ld terminals=%ld prob=%.4g mass=%.4g compact=%.4g grad=%.4g\n",
       steps,steps*256,groups,merged,ends,worst,merr,gerr,graderr);
    assert(merged && ends && worst<1e-11 && merr<1e-11 && gerr<1e-11 && graderr<2e-7);
}

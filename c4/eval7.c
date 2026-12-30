// 7x6 calibration: move-choice accuracy vs exact solver for zero-parameter evaluators.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#define W 7
#define H 6
static uint64_t LINES[69]; static int NL=0;
static uint64_t bit(int c,int r){return 1ULL<<(c*(H+1)+r);}
static uint64_t bm(int c){return bit(c,0);} static uint64_t tm(int c){return bit(c,H-1);}
static int align(uint64_t p){int d[4]={1,H,H+1,H+2};for(int i=0;i<4;i++){uint64_t m=p&(p>>d[i]);if(m&(m>>(2*d[i])))return 1;}return 0;}
static void initlines(void){int dd[4][2]={{1,0},{0,1},{1,1},{1,-1}};
 for(int c=0;c<W;c++)for(int r=0;r<H;r++)for(int k=0;k<4;k++){uint64_t m=0;int ok=1;
  for(int i=0;i<4;i++){int x=c+dd[k][0]*i,y=r+dd[k][1]*i;if(x<0||x>=W||y<0||y>=H){ok=0;break;}m|=bit(x,y);}
  if(ok)LINES[NL++]=m;}}
// mean-field field: P(line completes) if each empty cell is independently mine w.p. 1/2
static double field(uint64_t P,uint64_t M){uint64_t O=M^P;double f=0;
 for(int i=0;i<NL;i++){uint64_t L=LINES[i]; if(!(L&O))f+=ldexp(1,-(4-__builtin_popcountll(L&P))); if(!(L&P))f-=ldexp(1,-(4-__builtin_popcountll(L&O)));}
 return 0.99*f/(1+fabs(f));}
static uint64_t rng;
static inline uint64_t xr(void){rng^=rng<<13;rng^=rng>>7;rng^=rng<<17;return rng;}
static double rollout(uint64_t P,uint64_t M,int nr){ // mean outcome for side to move under uniform random play
 double s=0; for(int k=0;k<nr;k++){uint64_t p=P,m=M;int sign=1,res=0;
  for(;;){int cs[W],n=0;for(int c=0;c<W;c++)if(!(m&tm(c)))cs[n++]=c; if(!n){res=0;break;}
   int c=cs[xr()%n];uint64_t nm=m|(m+bm(c));uint64_t mine=p|(nm^m);
   if(align(mine)){res=sign;break;} p=p^m; p=(nm^m)^0; p=mine^nm; /* opp stones */ m=nm; sign=-sign;}
  s+=res;} return s/nr;}
// mode: 0 zero leaf, 1 field leaf, 2 rollout leaf
static double search(uint64_t P,uint64_t M,int d,double beta,int mode,int nr){
 if(d==0) return mode==0?0:mode==1?field(P,M):rollout(P,M,nr);
 double best=-1e9,acc=0;int any=0;
 for(int c=0;c<W;c++){if(M&tm(c))continue;uint64_t nm=M|(M+bm(c));uint64_t mine=P|(nm^M);double v;
  if(align(mine))v=1; else if(__builtin_popcountll(nm)==W*H)v=0; else v=-search(mine^nm,nm,d-1,beta,mode,nr);
  if(beta<=0){if(v>best)best=v;} else acc+=exp(beta*v); any=1;}
 if(!any)return 0; return beta<=0?best:log(acc)/beta;}
int main(int argc,char**argv){
 initlines(); FILE*f=fopen("labels.txt","r"); char seq[64]; int sc[W];
 static char seqs[2000][64]; static int lab[2000][W]; int n=0;
 while(fscanf(f,"%63s",seq)==1){for(int c=0;c<W;c++)fscanf(f,"%d",&sc[c]); strcpy(seqs[n],seq);memcpy(lab[n],sc,sizeof sc);n++;}
 double betas[]={0,1,4,16}; const char*bn[]={"inf (minimax)","1","4","16"};
 const char*mn[]={"zero leaf","mean-field leaf","diffusion leaf (32 rollouts)"};
 int maxd[]={6,6,4};
 for(int mode=0;mode<3;mode++)for(int bi=0;bi<4;bi++){ if(mode==2&&bi>1)continue;
  printf("%-30s beta=%-14s",mn[mode],bn[bi]);
  for(int d=1;d<=maxd[mode];d++){int crit=0,ok=0,qcrit=0,qok=0;
   #pragma omp parallel for reduction(+:crit,ok,qcrit,qok) schedule(dynamic)
   for(int i=0;i<n;i++){rng=0x9E3779B97F4A7C15ULL^(i*7919+d);
    uint64_t P=0,M=0;for(char*s=seqs[i];*s;s++){int c=*s-'1';uint64_t nm=M|(M+bm(c));P=(P|(nm^M))^nm;M=nm;} // P = stones of side to move
    // after loop P holds opponent-of-last-mover? recompute properly below
    P=0;M=0;for(char*s=seqs[i];*s;s++){int c=*s-'1';uint64_t nm=M|(M+bm(c));uint64_t mine=P|(nm^M);P=mine^nm;M=nm;}
    int best=-9,nopt=0,nleg=0,immwin=0; for(int c=0;c<W;c++)if(lab[i][c]!=-1000){int s=(lab[i][c]>0)-(lab[i][c]<0);if(s>best)best=s;}
    for(int c=0;c<W;c++)if(lab[i][c]!=-1000){nleg++;int s=(lab[i][c]>0)-(lab[i][c]<0);nopt+=(s==best);
      uint64_t nm=M|(M+bm(c)); if(align(P|(nm^M)))immwin=1;}
    if(nopt==nleg)continue;
    double bv=-1e9;int bc=-1;
    for(int c=0;c<W;c++){if(lab[i][c]==-1000)continue;uint64_t nm=M|(M+bm(c));uint64_t mine=P|(nm^M);double v;
     if(align(mine))v=1;else if(__builtin_popcountll(nm)==W*H)v=0;else v=-search(mine^nm,nm,d-1,betas[bi],mode,32);
     if(v>bv+1e-12){bv=v;bc=c;}}
    int s=(lab[i][bc]>0)-(lab[i][bc]<0); crit++; ok+=(s==best); if(!immwin){qcrit++;qok+=(s==best);} }
   printf(" d%d %.3f/%.3f",d,(double)ok/crit,(double)qok/qcrit); fflush(stdout);}
  printf("\n");}
}

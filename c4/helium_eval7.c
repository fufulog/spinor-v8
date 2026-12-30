// Helium calibration: compare mean-field vs self-consistent negative-space mul_nor/mul_sum at depths 1..5.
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
static int LIDX[69][4];
static void initlines(void){int dd[4][2]={{1,0},{0,1},{1,1},{1,-1}};
 for(int c=0;c<W;c++)for(int r=0;r<H;r++)for(int k=0;k<4;k++){uint64_t m=0;int ok=1;
  for(int i=0;i<4;i++){int x=c+dd[k][0]*i,y=r+dd[k][1]*i;if(x<0||x>=W||y<0||y>=H){ok=0;break;}
   int sq=x*(H+1)+y; m|=1ULL<<sq; LIDX[NL][i]=sq;}
  if(ok){LINES[NL++]=m;}}}

static double field_mf(uint64_t P,uint64_t M){uint64_t O=M^P;double f=0;
 for(int i=0;i<NL;i++){uint64_t L=LINES[i]; if(!(L&O))f+=ldexp(1,-(4-__builtin_popcountll(L&P))); if(!(L&P))f-=ldexp(1,-(4-__builtin_popcountll(L&O)));}
 return 0.99*f/(1+fabs(f));}

// Self-consistent negative-space multiplicative field (zero parameters).
// mode: 1=mf, 2=mul_nor_k4, 3=mul_sum_k8, 4=mul_logodds_k4, 5=mul_nor_k8
static double field_scf(uint64_t P, uint64_t M, int iters, int readout){
 uint64_t O = M ^ P;
 int n_me=0, n_op=0;
 int k_me[69], k_op[69], i_me[69], i_op[69];
 double mw[69], mb[69];
 for(int i=0;i<NL;i++){
  uint64_t L=LINES[i];
  if(!(L&O)){int k=4-__builtin_popcountll(L&P); if(k==0)return 1.0; k_me[n_me]=k; i_me[n_me]=i; mw[n_me]=1.0; n_me++;}
  if(!(L&P)){int k=4-__builtin_popcountll(L&O); if(k==0)return -1.0; k_op[n_op]=k; i_op[n_op]=i; mb[n_op]=1.0; n_op++;}
 }
 double aw[49], ab[49], pw[49], pb[49];
 for(int t=0;t<iters;t++){
  memset(aw,0,sizeof aw); memset(ab,0,sizeof ab);
  for(int j=0;j<n_me;j++){
   int idx=i_me[j]; double w=mw[j]/k_me[j];
   for(int q=0;q<4;q++){int s=LIDX[idx][q]; if(!(M&(1ULL<<s))) aw[s]+=w;}
  }
  for(int j=0;j<n_op;j++){
   int idx=i_op[j]; double w=mb[j]/k_op[j];
   for(int q=0;q<4;q++){int s=LIDX[idx][q]; if(!(M&(1ULL<<s))) ab[s]+=w;}
  }
  for(int c=0;c<W;c++)for(int r=0;r<H;r++){int s=c*(H+1)+r; double den=1.0+aw[s]+ab[s]; pw[s]=(0.5+aw[s])/den; pb[s]=(0.5+ab[s])/den;}
  for(int j=0;j<n_me;j++){int idx=i_me[j]; double p=1.0; for(int q=0;q<4;q++){int s=LIDX[idx][q]; if(!(M&(1ULL<<s))) p*=pw[s];} mw[j]=p;}
  for(int j=0;j<n_op;j++){int idx=i_op[j]; double p=1.0; for(int q=0;q<4;q++){int s=LIDX[idx][q]; if(!(M&(1ULL<<s))) p*=pb[s];} mb[j]=p;}
 }
 if(readout==0){ // noisy-OR difference
  double lw=0, lb=0;
  for(int j=0;j<n_me;j++){double v=mw[j]; if(v>0.999999)v=0.999999; lw+=log(1.0-v);}
  for(int j=0;j<n_op;j++){double v=mb[j]; if(v>0.999999)v=0.999999; lb+=log(1.0-v);}
  return (1.0 - exp(lw)) - (1.0 - exp(lb));
 } else if(readout==1){ // log-odds (unbounded -> squashed tanh for beta compatibility!)
  double lw=0, lb=0;
  for(int j=0;j<n_me;j++){double v=mw[j]; if(v>0.999999)v=0.999999; lw+=log(1.0-v);}
  for(int j=0;j<n_op;j++){double v=mb[j]; if(v>0.999999)v=0.999999; lb+=log(1.0-v);}
  return tanh(0.5*(lb - lw));
 } else { // sum difference
  double sw=0, sb=0;
  for(int j=0;j<n_me;j++) sw+=mw[j];
  for(int j=0;j<n_op;j++) sb+=mb[j];
  double f=sw-sb; return 0.99*f/(1.0+fabs(f));
 }
}

static double search(uint64_t P,uint64_t M,int d,double beta,int mode){
 if(d==0){
  if(mode==0) return field_mf(P,M);
  if(mode==1) return field_scf(P,M,4,0);
  if(mode==2) return field_scf(P,M,8,0);
  if(mode==3) return field_scf(P,M,4,1);
  return field_scf(P,M,8,2);
 }
 double best=-1e9,acc=0;int any=0;
 for(int c=0;c<W;c++){if(M&tm(c))continue;uint64_t nm=M|(M+bm(c));uint64_t mine=P|(nm^M);double v;
  if(align(mine))v=1; else if(__builtin_popcountll(nm)==W*H)v=0; else v=-search(mine^nm,nm,d-1,beta,mode);
  if(beta<=0){if(v>best)best=v;} else acc+=exp(beta*v); any=1;}
 if(!any)return 0; return beta<=0?best:log(acc)/beta;}

int main(void){
 initlines(); FILE*f=fopen("c4/labels.txt","r"); if(!f){f=fopen("labels.txt","r");}
 char seq[64]; int sc[W];
 static char seqs[2000][64]; static int lab[2000][W]; int n=0;
 while(fscanf(f,"%63s",seq)==1){for(int c=0;c<W;c++)fscanf(f,"%d",&sc[c]); strcpy(seqs[n],seq);memcpy(lab[n],sc,sizeof sc);n++;}
 double betas[]={0,4}; const char*bn[]={"inf","4"};
 const char*mn[]={"mean-field","mul_nor_k4","mul_nor_k8","mul_logodds_k4","mul_sum_k8"};
 for(int mode=0;mode<5;mode++)for(int bi=0;bi<2;bi++){
  printf("%-16s beta=%-4s",mn[mode],bn[bi]);
  for(int d=1;d<=5;d++){int crit=0,ok=0,qcrit=0,qok=0;
   #pragma omp parallel for reduction(+:crit,ok,qcrit,qok) schedule(dynamic)
   for(int i=0;i<n;i++){
    uint64_t P=0,M=0;for(char*s=seqs[i];*s;s++){int c=*s-'1';uint64_t nm=M|(M+bm(c));uint64_t mine=P|(nm^M);P=mine^nm;M=nm;}
    int best=-9,nopt=0,nleg=0,immwin=0; for(int c=0;c<W;c++)if(lab[i][c]!=-1000){int s=(lab[i][c]>0)-(lab[i][c]<0);if(s>best)best=s;}
    for(int c=0;c<W;c++)if(lab[i][c]!=-1000){nleg++;int s=(lab[i][c]>0)-(lab[i][c]<0);nopt+=(s==best);
      uint64_t nm=M|(M+bm(c)); if(align(P|(nm^M)))immwin=1;}
    if(nopt==nleg)continue;
    double bv=-1e9;int bc=-1;
    for(int c=0;c<W;c++){if(lab[i][c]==-1000)continue;uint64_t nm=M|(M+bm(c));uint64_t mine=P|(nm^M);double v;
     if(align(mine))v=1;else if(__builtin_popcountll(nm)==W*H)v=0;else v=-search(mine^nm,nm,d-1,betas[bi],mode);
     if(v>bv+1e-12){bv=v;bc=c;}}
    int s=(lab[i][bc]>0)-(lab[i][bc]<0); crit++; ok+=(s==best); if(!immwin){qcrit++;qok+=(s==best);} }
   printf(" d%d %.3f/%.3f",d,(double)ok/crit,(double)qok/qcrit); fflush(stdout);}
  printf("\n");}
}

// Full game-graph calibration on small Connect-4 boards.
// For every reachable position: exact WDL negamax, soft negamax (= series-parallel resistor network) at several beta,
// and the linear "diffusion" value (expected outcome under uniform random play = harmonic function on the game graph).
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
static int W,H;
#define NB 7
static const double BETAS[NB]={0.25,0.5,1,2,4,8,32};
typedef struct{uint64_t key; uint64_t pos,mask; int8_t exact; double soft[NB]; double rw; int8_t done;} Node;
static Node *T; static uint64_t CAP, N;
static uint64_t bottom_mask(int c){return 1ULL<<(c*(H+1));}
static uint64_t top_mask(int c){return 1ULL<<(H-1+c*(H+1));}
static uint64_t col_mask(int c){return ((1ULL<<H)-1)<<(c*(H+1));}
static int alignment(uint64_t p){
  int d[4]={1,H,H+1,H+2};
  for(int i=0;i<4;i++){uint64_t m=p&(p>>d[i]); if(m&(m>>(2*d[i])))return 1;}
  return 0;}
static Node* get(uint64_t pos,uint64_t mask){
  uint64_t key=pos+mask, h=(key*0x9E3779B97F4A7C15ULL)&(CAP-1);
  while(T[h].key && T[h].key!=key) h=(h+1)&(CAP-1);
  if(!T[h].key){T[h].key=key;T[h].pos=pos;T[h].mask=mask;N++; if(N*2>CAP){fprintf(stderr,"table full\n");exit(1);}}
  return &T[h];}
static int moves_played(uint64_t mask){return __builtin_popcountll(mask);}
// child value from side-to-move perspective; returns terminal flag via *term with value tv
static void solve(Node*n){
  if(n->done)return;
  uint64_t pos=n->pos,mask=n->mask; int best=-2; double sumexp[NB]={0}; double rws=0; int nm=0;
  for(int c=0;c<W;c++){ if(mask&top_mask(c))continue;
    uint64_t nmask=mask|(mask+bottom_mask(c)); uint64_t mine=pos|(nmask^mask);
    double v; int ev; double sv[NB];
    if(alignment(mine)){ev=1; v=1; for(int b=0;b<NB;b++)sv[b]=1;}
    else if(moves_played(nmask)==W*H){ev=0;v=0;for(int b=0;b<NB;b++)sv[b]=0;}
    else{ Node*ch=get(pos^mask, nmask); // child: side to move switches; child pos = opponent stones
      ch=get(pos^mask,nmask); solve(ch); ch=get(pos^mask,nmask);
      ev=-ch->exact; v=-ch->rw; for(int b=0;b<NB;b++)sv[b]=-ch->soft[b];}
    if(ev>best)best=ev; rws+=v; nm++; for(int b=0;b<NB;b++)sumexp[b]+=exp(BETAS[b]*sv[b]);}
  n=get(pos,mask); n->exact=best; n->rw=rws/nm; for(int b=0;b<NB;b++)n->soft[b]=log(sumexp[b])/BETAS[b]; n->done=1;}
int main(int argc,char**argv){
  W=atoi(argv[1]);H=atoi(argv[2]); CAP=1ULL<<atoi(argv[3]); T=calloc(CAP,sizeof(Node));
  Node*root=get(0,0); solve(root); root=get(0,0);
  // evaluation: for each nonterminal position, pick move by each evaluator, check optimal (exact WDL)
  long crit=0,ok_soft[NB]={0},ok_rw=0,ok_rand_num=0; double rand_acc=0; long tot=0;
  for(uint64_t i=0;i<CAP;i++){ if(!T[i].key)continue; Node*n=&T[i]; tot++;
    int ev[8]; double sv[8][NB], rv[8]; int nm=0, best=-2, cols[8];
    for(int c=0;c<W;c++){ if(n->mask&top_mask(c))continue;
      uint64_t nmask=n->mask|(n->mask+bottom_mask(c)); uint64_t mine=n->pos|(nmask^n->mask);
      if(alignment(mine)){ev[nm]=1;rv[nm]=1;for(int b=0;b<NB;b++)sv[nm][b]=1;}
      else if(moves_played(nmask)==W*H){ev[nm]=0;rv[nm]=0;for(int b=0;b<NB;b++)sv[nm][b]=0;}
      else{Node*ch=get(n->pos^n->mask,nmask); ev[nm]=-ch->exact; rv[nm]=-ch->rw; for(int b=0;b<NB;b++)sv[nm][b]=-ch->soft[b];}
      if(ev[nm]>best)best=ev[nm]; cols[nm]=c; nm++;}
    int nopt=0; for(int k=0;k<nm;k++) nopt+=(ev[k]==best);
    if(nopt==nm)continue; crit++; rand_acc+=(double)nopt/nm;
    int a=0; for(int k=1;k<nm;k++) if(rv[k]>rv[a])a=k; ok_rw+=(ev[a]==best);
    for(int b=0;b<NB;b++){int a=0; for(int k=1;k<nm;k++) if(sv[k][b]>sv[a][b])a=k; ok_soft[b]+=(ev[a]==best);} }
  printf("board %dx%d  positions %ld  critical (not all moves equal) %ld  root exact %d\n",W,H,tot,crit,root->exact);
  printf("  random move                 %.4f\n",rand_acc/crit);
  printf("  diffusion (uniform walk)    %.4f\n",(double)ok_rw/crit);
  for(int b=0;b<NB;b++)printf("  soft-minimax/resistor b=%-5g %.4f\n",BETAS[b],(double)ok_soft[b]/crit);
}

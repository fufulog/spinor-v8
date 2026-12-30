// SPDX-License-Identifier: GPL-3.0-or-later
// Small deterministic pawn races. Reuses exactly the chess response implementation.
// One full home rank per side. Single pushes, diagonal captures. A promotion, a
// wipeout or leaving the opponent with no legal move wins. No position is a draw.
#include "astra4_admit.cpp"
#include <array>
#include <unordered_map>
#include <iomanip>
#include <iostream>
using namespace std;
namespace {
using Mask=uint32_t;
constexpr int methods=12;
int W,H; Mask top,home,all;
double one[4096],shared[4096],octant[4096],slot[4096];
struct Board {Mask us,them;};
struct Summ {
    uint64_t n=0;
    array<double,methods> correct{};
    uint64_t changed=0,flip=0;
    void print(const char *what)const{
        cout<<' '<<what<<' '<<n<<' '<<changed<<' '<<flip;
        for(auto h:correct)cout<<' '<<(n?h/n:0.);
    }
}overall,quiet;
unordered_map<uint64_t,int8_t> memo;
Tree amp;
inline uint64_t key(Board b){return (uint64_t(b.them)<<32)|b.us;}
inline Mask reversal(Mask x){
    Mask out=0;
    while(x){int s=__builtin_ctz(x);x&=x-1;out|=1u<<((H-1-s/W)*W+s%W);}
    return out;
}
struct List{
    Board child[18];int n=0;
    List(Board b){
        if(!b.us||b.them&home)return;
        for(auto active=b.us;active;active&=active-1){
            int i=__builtin_ctz(active);int y=i+W;
            for(int d:{-1,0,1}){
                if((d==-1&&i%W==0)||(d==1&&i%W==W-1))continue;
                Mask dest=1u<<(y+d);
                if(d?!(b.them&dest):(b.us|b.them)&dest)continue;
                child[n++]={reversal(b.them&~dest),reversal((b.us^(1u<<i))|dest)};
            }
        }
    }
};
inline Record pack(Board b){
    Record r{};
    for(int c:{0,1}){
        auto active=c?b.them:b.us;
        for(;active;active&=active-1){
            int s=__builtin_ctz(active),x=s%W,y=s/W,a=x+8*y;
            int j=r.n++;r.src[j]=a;r.token[a]=1+c*6;
            if(x>0)r.targets[j]|=bit(a+(c?-8:8)-1);
            if(x<W-1)r.targets[j]|=bit(a+(c?-8:8)+1);
        }
    }
    return r;
}
int solve(Board b){
    auto k=key(b);
    if(auto p=memo.find(k);p!=memo.end())return p->second;
    List moves(b);
    if(!moves.n){memo[k]=-1;return -1;}
    int best=-2,worst=2;bool has=false;int truth[18];
    for(int i=0;i<moves.n;i++){
        int t=truth[i]=-solve(moves.child[i]);
        best=max(best,t);worst=min(worst,t);
        if(!List(moves.child[i]).n)has=true;
    }
    if(best!=worst){
        double eval[18][methods]{};
        for(int j=0;j<moves.n;j++){
            Board child=moves.child[j];
            if(!List(child).n){
                for(double&v:eval[j])v=1.e6;
                continue;
            }
            auto r=pack(child);
            eval[j][1]=double(__builtin_popcount(child.them)-__builtin_popcount(child.us));
            for(int t=1;t<=4;t++)eval[j][t+1]=-amp.forward(r,1,one,t,nullptr);
            double full=-amp.forward(r,1,one,32,nullptr);
            if(abs(eval[j][5]-full)>1.e-10)throw runtime_error("4th reply not exact");
            // Further ablations: suppress the contact family, only first reply,
            // or keep reserve and contact but no quiet origin families.
            double M=L2*eval[j][1]*tab.c[r.n][1],cancel=0,pass=0,contact=1;
            for(int q=0;q<r.n;q++){
                int a=r.src[q],side=r.token[a]>6;
                double score=1,straight=1;
                for(U z=r.targets[q];z;){
                    int x=next(z);
                    double v=amp.action(x,a,side,amp.src[x],amp.occ,32);
                    if(!r.token[x]){score+=v;straight+=1;}
                    else if(!side&&r.token[x]>6)contact+=tab.gain[r.n][1]*v;
                }
                cancel+=(side?1.:-1.)*log(score);pass+=(side?1.:-1.)*log(straight);
            }
            eval[j][6]=M+cancel;eval[j][7]=M+pass;eval[j][8]=M-log(contact);
            if(abs(M+cancel-log(contact)-full)>1.e-10)throw runtime_error("component decomposition");
            eval[j][9]=-amp.forward(r,1,shared,32,nullptr);
            eval[j][10]=-amp.forward(r,1,octant,32,nullptr);
            eval[j][11]=-amp.forward(r,1,slot,32,nullptr);
        }
        for(auto* stats:{&overall,&quiet}){
            if(stats==&quiet && has)continue;
            stats->n++;
            double p3=0;
            for(int c=0;c<methods;c++){
                double peak=-1e300;
                for(int j=0;j<moves.n;j++)peak=max(peak,eval[j][c]);
                int tied=0,ok=0;for(int j=0;j<moves.n;j++)if(abs(peak-eval[j][c])<1e-10){tied++;ok+=truth[j]==best;}
                double p=double(ok)/tied;
                stats->correct[c]+=p;
                if(c==4)p3=p;
                if(c==5&&abs(p3-p)>1e-10){stats->changed++;if(p>p3)stats->flip++;}
            }
        }
    }
    memo[k]=best;return best;
}
}
int main(){
    cout<<setprecision(12);
    fill_n(one,4096,1.);
    for(auto shape:{pair{3,3},pair{4,4},pair{3,6},pair{4,5},pair{5,4},pair{4,6}}){
        W=shape.first;H=shape.second;home=(1u<<W)-1;top=home<<((H-1)*W);
        for(int n=0;n<33;n++){
            tab.c[n][1]=2.-2./W;tab.gain[n][1]=exp2(tab.c[n][1]);
        }
        fill_n(shared,4096,1./(2.-2./W));fill_n(octant,4096,1./8);fill_n(slot,4096,.5);
        memo.clear();overall={};quiet={};
        int value=solve({home,top});
        cout<<W<<' '<<H<<' '<<value<<' '<<memo.size();overall.print("all");quiet.print("quiet");cout<<endl;
    }
}

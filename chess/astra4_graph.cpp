// SPDX-License-Identifier: GPL-3.0-or-later
// Same conductance and same neutral frontier for chess, C4, normal and misere TTT.
#define ASTRA4_EMBED
#include "astra4_data.cpp"
#include <iomanip>
#include <cmath>
#include <array>
#include <vector>
using std::string;
namespace {
struct Flux{
    // X(t) = t^v * (a + b/t + O(t^-2)).  f = X(exp(4)), a prior finite-temperature control.
    int v=0;double a=1,b=0,f=1;
    static Flux terminal(int v){return Flux{v,1,0,std::exp(4.*v)};}
    Flux reversed() const {return {-v,1/a,-b/(a*a),1/f};}
    void add(Flux z){
        f+=z.f;
        if(v<z.v){b=z.b+(v==z.v-1?a:0);a=z.a;v=z.v;}
        else if(v==z.v){a+=z.a;b+=z.b;}
        else if(v==z.v+1)b+=z.a;
    }
};
constexpr int controls=4;
int cmp(Flux x,Flux y,int mode){
    auto sign=[](double a,double b){return int(a>b+1e-11*(1+std::abs(b)))-int(a<b-1e-11*(1+std::abs(b)));};
    if(mode==3)return sign(x.f,y.f);
    if(x.v!=y.v)return x.v-y.v;
    if(!mode)return 0;
    int k=sign(x.a,y.a);
    if(k||mode==1)return k;
    return sign(x.b,y.b);
}
template<typename Game> Flux backup(Game& g,int d){
    if(!d)return {};
    Flux z{-2,0,0,0};
    // Visit only legal actions. A terminal draw and a neutral cut have the same load.
    g.each(d,[&](auto action,int outcome){
        Flux child{};
        if(outcome!=2)child=Flux::terminal(outcome);
        else if(d>1){
            g.push(action);child=backup(g,d-1).reversed();g.pop(action);
        }
        z.add(child);
    });
    return z.v==-2?Flux{}:z;
}
template<typename Game> void measure(Game&g,const string&row,int maxd,bool quiet,int nlegal){
    std::cout<<row<<' '<<quiet<<' '<<nlegal;
    for(int d=1;d<=maxd;d++){
        std::array<Flux,controls>best{};
        int count[controls]{},good[controls]{};
        g.each(d,[&](auto action,int outcome){
            Flux x{};
            bool ok=g.correct(action);
            if(outcome!=2)x=Flux::terminal(outcome);
            else if(d>1){
                g.push(action);x=backup(g,d-1).reversed();g.pop(action);
            }
            for(int k=0;k<controls;k++){
                int code=count[k]?cmp(x,best[k],k):1;
                if(code>0){best[k]=x;count[k]=0;good[k]=0;}
                if(code>=0){count[k]++;good[k]+=ok;}
            }
        });
        for(int k=0;k<controls;k++)std::cout<<' '<<double(good[k])/count[k]<<' '<<count[k];
    }
    std::cout<<'\n';
}
struct Chess{
    Position&b;
    string answer;
    bool correct(Move m){return name(m)==answer;}
    void push(Move m){b.do_move(m);}
    void pop(Move m){b.undo_move(m);}
    template<class F> void each(int depth,F fun){
        if(b.is_draw(0)||insufficient(b))return;
        for(auto m:MoveList<ALL>(b)){
            int y=2;
            // Non-checkmate terminal draws at horizon equal unresolved.
            if(b.gives_check(m)){b.do_move(m);if(!MoveList<ALL>(b).size())y=1;b.undo_move(m);}
            fun(m,y);
        }
    }
};
using U=uint64_t;
struct C4{
    struct Pair{U p=0,m=0;};
    Pair st[44]; int at=0;
    int truth[7]{},best=-2;
    bool correct(int x){return truth[x]==best;}
    static bool align(U p){for(int d:{1,6,7,8}){auto q=p&(p>>d);if(q&(q>>(2*d)))return true;}return false;}
    static U next(U m,int c){return m|(m+(U(1)<<(7*c)));}
    void push(int c){auto [p,m]=st[at];auto n=next(m,c);st[++at]={p^m,n};}
    void pop(int){at--;}
    template<class F> void each(int depth,F fun){
        auto [p,m]=st[at];
        for(int c=0;c<7;c++)if(!(m&(U(1)<<(7*c+5)))){
            auto n=next(m,c);
            fun(c,align(p|(n^m))?1:at==41?0:2);
        }
    }
};
struct TTT{
    int p=0,q=0,r=1,truth[512]{},best=-2;
    bool correct(int x){return truth[x]==best;}
    void push(int x){std::swap(p,q);q|=x;}
    void pop(int x){q^=x;std::swap(p,q);}
    bool win(int x){for(int mask:{7,56,448,73,146,292,273,84})if((x&mask)==mask)return true;return false;}
    template<class F> void each(int depth,F fun){
        for(int v=511^(p|q);v;v&=v-1){
            int t=v&-v; fun(t,win(p|t)?r:(v==t&&(p|q|t)==511?0:2));
        }
    }
};
}
int main(int argc,char**argv){
    int maxd=std::stoi(argv[1]);
    string namegame=argv[2];std::cout<<std::setprecision(14);
    if(namegame=="chess"){
        auto ptr=std::make_unique<Position>();auto& b=*ptr;string fen,cp,m;int id;
        while(std::cin>>id){
            std::getline(std::cin>>std::ws,fen,';');std::getline(std::cin,cp,';');std::getline(std::cin,m);
            if(auto e=b.set(fen,false))throw std::runtime_error(e->what());
            Chess g{b,m};int legal=0,quiet=1;
            g.each(1,[&](auto act,int s){legal++;if(s!=2)quiet=0;});
            if(!legal)throw std::runtime_error("unexpected terminal FEN");
            measure(g,std::to_string(id),maxd,quiet,legal);
        }
    }else if(namegame=="c4"){
        string moves;
        while(std::cin>>moves){
            C4 g;
            for(char c:moves)g.push(c-'1');
            int lab[7],lo=2;
            for(int c=0;c<7;c++){
                std::cin>>lab[c];if(lab[c]==-1000)continue;
                auto t=g.truth[c]=int(lab[c]>0)-int(lab[c]<0);
                g.best=std::max(g.best,t);lo=std::min(lo,t);
            }
            if(lo==g.best)continue;
            int count=0,quiet=1;
            g.each(1,[&](int c,int s){if(lab[c]==-1000)throw std::runtime_error("bad C4 labels");++count;if(s==1)quiet=0;});
            measure(g,moves,maxd,quiet,count);
        }
    }else{
        int p,q,r;
        while(std::cin>>p>>q>>r){
            TTT g;g.p=p;g.q=q;g.r=r;int lo=2,count=0,quiet=1;
            g.each(1,[&](int x,int s){
                std::cin>>g.truth[x];g.best=std::max(g.best,g.truth[x]);lo=std::min(lo,g.truth[x]);
                ++count;if(s!=2)quiet=0;
            });
            if(lo<g.best)measure(g,std::to_string((p<<9)+q),maxd,quiet,count);
        }
    }
}

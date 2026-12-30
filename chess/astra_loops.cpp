// Local reply trees. Uses only the position, attack and move generation portion of
// the adjacent Stockfish tree (GPL-3.0-or-later). Run via astra_verify.py --benchmark.
// Each theta is log |q|^2. Reverse-mode gradients through the exact scalar quotient.
#include "position.h"
#include "movegen.h"
#include <iostream>
#include <fstream>
#include <string>
#include <memory>
#include <cmath>
#include <random>
#include <vector>
#include <array>
#include <algorithm>
#include <iomanip>
using namespace Stockfish;
using namespace std;
namespace {
constexpr int TABLE=4096;
using Weights=array<double,TABLE>;
using Rates=array<double,7>;
Rates c[33], k[33];
void init(){
    for(int n=2;n<=32;n++){
        double v=1;
        c[n][PAWN]=1.75; c[n][KNIGHT]=5.25;
        for(int d=1;d<=7;d++){
            double t=(8.-d)/8.;
            c[n][ROOK]+=4*t*v; c[n][BISHOP]+=4*t*t*v;
            v*=(65.-n-d)/(64.-d);
        }
        c[n][QUEEN]=c[n][ROOK]+c[n][BISHOP];
        for(int t=1;t<=6;t++) k[n][t]=exp2(c[n][t]);
    }
}
string uci(Move m) {
    auto name=[](Square s){return string(1,char('a'+file_of(s)))+char('1'+rank_of(s));};
    Square x=m.from_sq(),y=m.to_sq();
    if(m.type_of()==CASTLING) y=make_square(x<y ? FILE_G:FILE_C,rank_of(x));
    return name(x)+name(y)+(m.type_of()==PROMOTION?string(1," pnbrqk"[m.promotion_type()]):"");
}
struct Sample{string fen, best; int cp;};
vector<Sample> read(const string& path,int skip,int count) {
    ifstream f(path); vector<Sample> result; string line;
    if(!f)throw runtime_error("missing data file "+path);
    while(skip-- > 0) getline(f,line);
    while(count-- > 0 && getline(f,line)){
        auto a=line.find(';'),b=line.rfind(';');
        result.push_back({line.substr(0,a),line.substr(b+1),stoi(line.substr(a+1,b-a-1))});
    }
    return result;
}
struct Node{double x,adj;};
struct Edge{
    int dest,child,id;
    double gain,cost,flow;
};
struct Field{
    vector<Node> nodes;
    vector<Edge> edges;
    double h;
    // A token on a fixed square can be used at most once. The present
    // attack masks remain frozen throughout these computations.
    void add(const Position& b, Square x, Bitboard us, Bitboard them, Color side,
             int n,int loops,int dest,double gain) {
        if(!loops)return;
        for(Bitboard a=us;a;){
            Square i=pop_lsb(a);
            PieceType t=type_of(b.piece_on(i));
            if(t==KING && them)continue;
            int child=-1;
            if(them && loops>1) {
                child=int(nodes.size()); nodes.push_back({0,0});
            }
            int flip=side==BLACK?56:0;
            edges.push_back({dest,child,64*(int(i)^flip)+(int(x)^flip),gain,k[n][t],0.});
            if(child>=0)add(b,x,them,us^square_bb(i),~side,n,loops-1,child,1.);
        }
    }
    void build(const Position& b, int loops){
        Color side=b.side_to_move(); int n=popcount(b.pieces());
        h=0;
        for(int t=1;t<=5;t++)
            h+=c[n][t]*(popcount(b.pieces(side,PieceType(t)))-popcount(b.pieces(~side,PieceType(t))));
        edges.clear();nodes.assign(3,{1,0});
        for(Bitboard mask=~(b.pieces(side)|b.pieces(KING));mask;){
            Square x=pop_lsb(mask);
            Bitboard a=b.attackers_to(x),p=a&b.pieces(side),q=a&b.pieces(~side);
            if(b.empty(x)){
                add(b,x,p,q,side,n,loops,0,1.);
                add(b,x,q,p,~side,n,loops,1,1.);
            }else add(b,x,p,q,side,n,loops,2,k[n][type_of(b.piece_on(x))]);
        }
    }
    // Scores in nats. Each evaluation follows a new build().
    double eval(const Weights& w){
        for(auto it=edges.rbegin();it!=edges.rend();++it) {
            Edge& e=*it;
            double z=e.child>=0?nodes[e.child].x:0.;
            e.flow=e.gain*w[e.id]/(1+e.cost*z);
            nodes[e.dest].x+=e.flow;
        }
        return h*log(2.)+log(nodes[0].x/nodes[1].x)+log(nodes[2].x);
    }
    void backward(double d,Weights& grad){
        for(int i=0;i<3;i++)nodes[i].adj=(i==1?-d:d)/nodes[i].x;
        for(auto& e:edges){
            double dy=nodes[e.dest].adj*e.flow;
            grad[e.id]+=dy;
            if(e.child>=0){
                Node& u=nodes[e.child]; u.adj-=dy*e.cost/(1+e.cost*u.x);
            }
        }
    }
};
struct Model{
    Weights theta{}, avg{},sq{},w{},g{};
    // Componentwise Adam on four raw quaternion components is a different
    // optimizer from Adam on log |q|^2. The forward map only needs their norm.
    array<Weights,4> q{}, qm{}, qv{};
    bool quat=false;
    int step=0;
    Model(){
        w.fill(1.);
        mt19937 gen(17);
        normal_distribution<double> rnd;
        for(int j=0;j<TABLE;++j) {
            double norm=0.;
            for(auto& plane:q){plane[j]=rnd(gen);norm+=plane[j]*plane[j];}
            for(auto& plane:q)plane[j]/=sqrt(norm);
        }
    }
    void update(int batch,double lr){
        step++;
        double f=lr*sqrt(1.-pow(.999,step))/(1.-pow(.9,step));
        for(int j=0;j<TABLE;j++){
            double a=g[j]/batch;g[j]=0;
            avg[j]=.9*avg[j]+.1*a; sq[j]=.999*sq[j]+.001*a*a;
            if(quat){
                double norm=0.;
                for(int r=0;r<4;r++){
                    double dq=2*q[r][j]*a/w[j];
                    qm[r][j]=.9*qm[r][j]+.1*dq;
                    qv[r][j]=.999*qv[r][j]+.001*dq*dq;
                    q[r][j]-=f*qm[r][j]/(sqrt(qv[r][j])+1e-8);
                    norm+=q[r][j]*q[r][j];
                }
                w[j]=norm;theta[j]=log(norm);
            } else {
                theta[j]-=f*avg[j]/(sqrt(sq[j])+1e-8);
                w[j]=exp(theta[j]);
            }
        }
    }
};
struct Experiment {
    Model model;
    unique_ptr<Position> pos=make_unique<Position>();
    array<Field,MAX_MOVES> child;
    Field root;
    vector<double> vals;
    int label;
    void load(const Sample& s){
        if(auto e=pos->set(s.fen,false))throw runtime_error(e->what());
    }
    void check_gradient(const vector<Sample>& test){
        mt19937 seed(1);
        normal_distribution<double> rnd;
        Weights delta;
        for(double& d:delta)d=rnd(seed);
        double err=0.;
        for(int t=0;t<32;t++){
            load(test.at(t));
            root.build(*pos,4);
            root.eval(model.w);
            Weights gradient{};
            root.backward(1.,gradient);
            double pred=0.,diff=0.;
            for(int i=0;i<TABLE;i++)pred+=delta[i]*gradient[i];
            for(double step:{1.e-5,-1.e-5}){
                Weights trial;
                for(int j=0;j<TABLE;j++)trial[j]=exp(step*delta[j]);
                root.build(*pos,4);
                diff+=root.eval(trial)/(2*step);
            }
            err=max(err,abs(pred-diff));
        }
        cout<<"gradient max absolute error "<<err<<endl;
        if(!(err<1.e-6))throw runtime_error("gradient mismatch");
    }
    bool children(const Sample& s,int depth){
        vals.clear();label=-1;
        bool mate=false;
        for(Move m:MoveList<ALL>(*pos)){
            int i=int(vals.size());
            if(uci(m)==s.best)label=i;
            pos->do_move(m);
            bool terminal=pos->checkers() && !MoveList<ALL>(*pos).size();
            if(terminal){mate=true; vals.push_back(1e10);}
            else {child[i].build(*pos,depth); vals.push_back(-child[i].eval(model.w));}
            pos->undo_move(m);
        }
        if(label<0)throw runtime_error("UCI move mismatch: "+s.fen+" "+s.best);
        return mate;
    }
    void train(const vector<Sample>& data){
        mt19937 rng(0); vector<int> order;
        for(int j=0;j<int(data.size());j++)order.push_back(j);
        for(int depth:{1,2,3}){
            shuffle(order.begin(),order.end(),rng);
            int batch=0,count=0; double total=0.;
            for(int ix:order){
                auto& s=data[ix];load(s);
                if(children(s,depth)||vals.size()==1)continue;
                double top=*max_element(vals.begin(),vals.end()),sum=0;
                total+=top-vals[label];
                for(auto& v:vals)sum+=(v=exp(v-top));
                total+=log(sum);
                for(int i=0;i<int(vals.size());i++)child[i].backward((i==label)-vals[i]/sum,model.g);
                count++;
                if(++batch==64){model.update(batch,.02);batch=0;}
            }
            if(batch)model.update(batch,.02);
            cout<<"train depth "<<depth<<" rows "<<count<<" move cross entropy "<<total/count<<endl;
        }
        int used=0;double sq=0.,mean=0.;
        for(int j=0;j<TABLE;j++)if(model.sq[j]){
            used++;sq+=model.theta[j]*model.theta[j];mean+=model.theta[j];
        }
        if(used)cout<<"updated slots "<<used<<" log-weight mean "<<mean/used<<" RMS "<<sqrt(sq/used)<<endl;
    }
    void test(const vector<Sample>& test,const string& tag){
        for(int depth:{1,2,3,4,5,64}){
            int eligible=0,correct=0;double matches=0.,xent=0.;int alt=0;
            for(auto& s:test){
                load(s);
                root.build(*pos,depth);double val=root.eval(model.w);
                if(abs(s.cp)>50){eligible++;correct+=((val>1e-10)==(s.cp>0));}
                bool mate=children(s,depth);
                double top=*max_element(vals.begin(),vals.end());
                int ties=0;double sum=0;
                for(auto v:vals){ties+=top-v<1e-10;sum+=exp(v-top);}
                if(top-vals[label]<1e-10)matches+=1./ties;
                if(!mate && vals.size()>1){xent+=log(sum)+top-vals[label];alt++;}
            }
            cout<<tag<<" depth "<<depth<<" sign "<<correct<<"/"<<eligible
                <<" expected hits "<<matches<<"/"<<test.size()<<" nll "<<xent/alt<<endl;
        }
    }
    struct Pair{int v;double mass;};
    // Leading two asymptotic terms of the exact tree recurrence.
    // Every unexpanded leaf is neutral. At horizon one, only checks
    // need a board push to distinguish immediate wins from neutral leaves.
    Pair solve(int depth){
        MoveList<ALL> moves(*pos);
        if(!moves.size())return {pos->checkers()?-1:0,1};
        Pair parent{-2,0};
        for(Move m:moves){
            Pair child{0,1};
            if(depth>1 || pos->gives_check(m)){
                pos->do_move(m);
                if(depth>1)child=solve(depth-1);
                else if(!MoveList<ALL>(*pos).size())child.v=-1;
                pos->undo_move(m);
            }
            if(-child.v>parent.v)parent={-child.v,0};
            if(-child.v==parent.v)parent.mass+=1/child.mass;
        }
        return parent;
    }
    void bare(const vector<Sample>& rows,int depth){
        double hits=0,hard=0;int n=0,sign=0;
        for(auto& s:rows){
            load(s);
            vector<Pair> scores;int truth=-1;Pair v{-2,0};
            for(Move m:MoveList<ALL>(*pos)){
                if(s.best==uci(m))truth=int(scores.size());
                pos->do_move(m);Pair child=solve(depth-1);pos->undo_move(m);
                Pair score{-child.v,1/child.mass};scores.push_back(score);
                if(score.v>v.v)v={score.v,0};
                if(score.v==v.v)v.mass+=score.mass;
            }
            if(truth<0)throw runtime_error("missing reference move");
            double top=0;int tie=0,eq=0;
            for(auto a:scores)if(a.v==v.v){top=max(top,a.mass);eq++;}
            for(auto a:scores)tie+=a.v==v.v && top-a.mass<1e-10;
            if(scores[truth].v==v.v){
                hard+=1./eq;
                if(top-scores[truth].mass<1e-10)hits+=1./tie;
            }
            if(abs(s.cp)>50){
                ++n;sign+=((v.v>0||(v.v==0 && v.mass>1+1e-10))==(s.cp>0));
            }
        }
        cout<<"neutral "<<depth<<" sign "<<sign<<"/"<<n<<" hits "<<hits<<"/"<<rows.size()
            <<" hard "<<hard<<endl;
    }
};
}
int main(int argc,char** argv){
    init();cout<<setprecision(9);
    auto test=read("fens.txt",0,2000);
    Experiment ex;
    int size=argc>1?stoi(argv[1]):16000;
    if(size<0){
        for(int d=2;d<=-size;d++)ex.bare(test,d);
        return 0;
    }
    ex.check_gradient(test);
    ex.test(test,"unit");
    if(size){
        auto rows=read("data.txt",6000,size);
        ex.train(rows);
        ex.test(test,"fit");
        auto quat=make_unique<Experiment>();
        quat->model.quat=true;
        quat->train(rows);
        quat->test(test,"quaternion");
    }
}

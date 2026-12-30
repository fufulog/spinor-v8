// SPDX-License-Identifier: GPL-3.0-or-later
// Trained branching edge masses. Standalone fixed-depth alpha-beta, no qsearch.
// Loads one binary array produced by astra4_weights.py (exp(log det)).
#define ASTRA4_EMBED
#include "astra4_data.cpp"
#include "astra4_admit.cpp"
#include <iomanip>
#include <cstdlib>
using namespace Stockfish;
namespace {
constexpr double INF=1e9;
int roles=0;
std::vector<double> mass;
Tree tree;
double leaf(Position&b,int horizon){
    auto r=encode(b,0,false);
    return tree.forward(r,roles,mass.data(),horizon,nullptr)/(L2*1.75);
}
double alpha(Position&b,int n,int d,double a,double beta){
    MoveList<ALL>legal(b);
    if(!legal.size())return b.checkers()?-INF:0.;
    if(b.is_draw(0)||insufficient(b))return 0.;
    if(!d)return leaf(b,n);
    double best=-INF;
    for(auto m:legal){
        b.do_move(m);
        double z=-alpha(b,n,d-1,-beta,-a);
        b.undo_move(m);
        best=std::max(best,z);a=std::max(a,best);
        if(a>=beta)break;
    }
    return best;
}
}
int main(int argc,char**argv){
    if(argc!=3)return 1;
    roles=std::stoi(argv[1]);mass.resize(roles*4096);
    std::ifstream f(argv[2],std::ios::binary);
    if(!f.read((char*)mass.data(),mass.size()*8))return 2;
    auto ptr=std::make_unique<Position>();auto&b=*ptr;
    std::cout<<std::setprecision(15);std::string row;
    while(std::getline(std::cin,row)){
        std::istringstream q(row);int n,d;q>>n>>d;
        std::string fen,mv;std::getline(q>>std::ws,fen,';');
        if(auto e=b.set(fen,false))throw std::runtime_error(e->what());
        while(q>>mv){
            bool seen=false;
            for(auto m:MoveList<ALL>(b))if(name(m)==mv){seen=true;b.do_move(m);break;}
            if(!seen)throw std::runtime_error("bad history");
        }
        std::cout<<leaf(b,n);
        if(d>0)for(auto m:MoveList<ALL>(b)){
            b.do_move(m);double x=-alpha(b,n,d-1,-INF,INF);b.undo_move(m);
            std::cout<<" "<<name(m)<<" "<<x;
        }
        std::cout<<std::endl;
    }
}

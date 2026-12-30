// Seven bits per column including one sentinel, as in c4/eval7.c.
#include <cstdint>
#include <cmath>
#include <array>
#include <algorithm>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
using namespace std;
constexpr int W=7,H=6;
uint64_t bm(int c){return 1ULL<<(7*c);}
uint64_t top_cell(int c){return bm(c)<<5;}
bool align(uint64_t p){
    for(int d:{1,6,7,8}){
        auto pair=p&(p>>d);
        if(pair&(pair>>(2*d)))return true;
    }
    return false;
}
struct Value{
    int exact;
    double count, finite;
    Value invert()const{return {-exact,1./count,1./finite};}
};
Value value(uint64_t P,uint64_t M,int depth){
    if(depth==0 || __builtin_popcountll(M)==W*H)return {0,1,1};
    Value v{-2,0,0};
    for(int c=0;c<W;c++){
        if(M&top_cell(c))continue;
        uint64_t N=M|(M+bm(c)),mine=P|(N^M);
        Value u=align(mine)? Value{1,1,exp(4.)}:value(mine^N,N,depth-1).invert();
        if(u.exact>v.exact){v.exact=u.exact;v.count=0;}
        if(u.exact==v.exact)v.count+=u.count;
        v.finite+=u.finite;
    }
    return v;
}
struct Row{
    int n=0,hardLeft=0,hardCenter=0,lexLeft=0,softLeft=0;
    double hardMean=0,lexMean=0,softMean=0;
    void add(int leg[],bool ok[],Value a[]){
        int g=-2;double h=-1,z=-1;
        for(int j=0;j<W;j++)if(leg[j]){
            if(a[j].exact>g){g=a[j].exact;h=-1;}
            if(g==a[j].exact)h=max(h,a[j].count);
            z=max(z,a[j].finite);
        }
        ++n; int k=0,l=0,m=0,c=9; int kk=0,ll=0,mm=0;bool co=false;
        for(int j=0;j<W;j++)if(leg[j]){
            if(a[j].exact==g){
                if(!k)hardLeft+=ok[j];
                if(abs(3-j)<c){c=abs(3-j);co=ok[j];}
                k++;kk+=ok[j];
                if(h-a[j].count<1e-11){
                    if(!l)lexLeft+=ok[j];
                    l++;ll+=ok[j];
                }
            }
            if(z-a[j].finite<1e-11){
                if(!m)softLeft+=ok[j];
                m++;mm+=ok[j];
            }
        }
        hardCenter+=co;hardMean+=double(kk)/k;lexMean+=double(ll)/l;softMean+=double(mm)/m;
    }
    void print(int depth){
        cout<<depth<<' '<<n<<' '<<double(hardLeft)/n<<' '<<double(hardCenter)/n<<' '<<hardMean/n
            <<' '<<double(lexLeft)/n<<' '<<lexMean/n<<' '<<double(softLeft)/n<<' '<<softMean/n<<endl;
    }
};
int main(){
    cout<<setprecision(6)<<"depth n hardLeft hardCenter hardMean lexLeft lexMean softLeft softMean"<<endl;
    for(int depth=1;depth<=6;depth++){
        ifstream f("../c4/labels.txt"); if(!f)return 1; string seq; Row all,quiet;
        while(f>>seq){
            int lab[W],leg[W],best=-2;bool ok[W],imm=false,critical=false;
            for(int c=0;c<W;c++){f>>lab[c];leg[c]=(lab[c]!=-1000);
                lab[c]=(lab[c]>0)-(lab[c]<0);if(leg[c])best=max(best,lab[c]);}
            for(int c=0;c<W;c++){ok[c]=(lab[c]==best);if(leg[c]&&!ok[c])critical=true;}
            if(!critical)continue;
            uint64_t P=0,M=0;
            for(char cc:seq){uint64_t N=M|(M+bm(cc-'1'));P=(P|(N^M))^N;M=N;}
            Value a[W];
            for(int c=0;c<W;c++)if(leg[c]){
                uint64_t N=M|(M+bm(c)),mine=P|(N^M);
                if(align(mine)){imm=true;a[c]={1,1,exp(4.)};}
                else a[c]=value(mine^N,N,depth-1).invert();
            }
            all.add(leg,ok,a); if(!imm)quiet.add(leg,ok,a);
        }
        all.print(depth); quiet.print(depth);
    }
}

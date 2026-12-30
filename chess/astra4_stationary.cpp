// Compact stationary conflict model with a separate set of ports at each target.
// Unlike the finite reply tree, a participant can reappear. No x-ray update.
#include "astra4_admit.cpp"
#include <cstdio>
#include <iostream>
struct Pair {
    int m[2]{},loc[2][16]{};
    double liab[2][16]{};
    bool king[2]{};
    double response(int me,double their)const{
        double ans=0;
        for(int j=0;j<m[me];j++)ans+=1./(1.+liab[me][j]*their);
        if(king[me]&&!(king[me^1]||m[me^1]))ans+=1.;
        return ans;
    }
};
int main(int argc,char**argv){
    Record r;
    double residual=0.;
    constexpr int K=9;
    while(std::fread(&r,sizeof(r),1,stdin)){
        Pair contest[64]{};double p[K][32]{},t[K]{};
        const double*gain=tab.gain[r.n];
        double M=0.;
        for(int j=0;j<r.n;j++){
            int from=r.src[j],z=r.token[from],me=z>6,typ=z-me*6;
            M+=(me?-1.:1.)*tab.c[r.n][typ];
            for(auto mask=r.targets[j];mask;){
                int b=next(mask);auto&C=contest[b];
                if(typ==6)C.king[me]=true;
                int k=C.m[me];
                C.loc[me][k]=j;
                C.liab[me][k]=typ==6?0.:gain[typ];
                C.m[me]++;
            }
        }
        for(int b=0;b<64;b++){
            auto&C=contest[b];
            if(!(C.m[0]||C.m[1])||r.token[b]==6||r.token[b]==12)continue;
            // Unavailable royal moves are fixed zero boundaries at jointly guarded sites.
            if(C.m[0]&&C.m[1])for(int side:{0,1})if(C.king[side]){
                C.king[side]=false;
                for(int j=0;j<C.m[side];j++)if(!C.liab[side][j]){
                    int last=--C.m[side];C.loc[side][j]=C.loc[side][last];C.liab[side][j]=C.liab[side][last];break;
                }
            }
            auto sum=[&](int me,double other){
                double out=0;for(int j=0;j<C.m[me];j++)out+=1./(1.+C.liab[me][j]*other);
                return out;
            };
            double h=C.m[0],l=0;
            if(!C.m[1])l=h;
            else for(int k=0;k<60;k++){
                double x=(h+l)*.5;
                if(sum(0,sum(1,x))>x)l=x;else h=x;
            }
            double a=.5*(l+h),q=sum(1,a);
            residual=std::max(residual,std::abs(sum(0,q)-a));
            double x=0,y=0;
            for(int iter=1;iter<=9;iter++){
                if(iter==9){x=a;y=q;}
                for(int c=0;c<2;c++){
                    if(r.token[b]&&(c||r.token[b]<=6))continue;
                    for(int j=0;j<C.m[c];j++){
                        double u=1./(1.+C.liab[c][j]*(c?x:y));
                        if(r.token[b])t[iter-1]+=gain[r.token[b]-6]*u;
                        else p[iter-1][C.loc[c][j]]+=u;
                    }
                }
                auto nx=sum(0,y);y=sum(1,x);x=nx;
            }
        }
        double result[K]{};
        for(int k=0;k<K;k++){
            double z=M+std::log2(1+t[k]);
            for(int i=0;i<r.n;i++)z+=(r.token[r.src[i]]>6?-1.:1.)*std::log2(1.+p[k][i]);
            result[k]=z/1.75;
        }
        if(std::fwrite(result,sizeof(double),K,stdout)!=K)return 1;
    }
    std::cerr<<"largest fixed point residual "<<residual<<'\n';
}

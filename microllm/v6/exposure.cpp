#define V6_IMPORT
#include "corpus.cpp"
#include <sstream>
U next(U& state) {
    U z=(state+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
int main(int argc,char**argv) {
    int steps=argc>1?atoi(argv[1]):1500;
    int seed=argc>2?atoi(argv[2]):0;
    require(steps>0 && seed>=0,"args");
    Guard g;
    const string path="runs/v6/corpus/";
    std::unordered_set<int> flagged,direct;
    vector<size_t> offsets;
    for(const char* file:{"data/blood_val.bin","data/blood_test.bin"}) {
        Mapping m(file);offsets.push_back(g.text.size());
        m.docs([&](S raw){g.index(raw);});
    }
    Mapping base_corpus("data/blood_train_v3.bin");
    std::ifstream audit(path+"audit.tsv");
    string line;getline(audit,line);
    vector<std::pair<size_t,size_t>> bad;
    size_t off=0;
    while(getline(audit,line)) {
        std::istringstream fields(line);string group,sha,norm,reason;size_t len,n,m;
        fields>>group>>sha>>norm>>len>>n>>m>>reason;
        if(group!="base")break;
        require(off+len<base_corpus.size && base_corpus.p[off+len]==0,"record mismatch");
        if(reason.find("eval_")==0) {
            S b=body({base_corpus.p+off,len});require(digest(b)==sha,"mismatched record");
            string c=compact(b);g.long_run(c,&flagged);g.similar(c,&flagged);
            bad.emplace_back(off,off+len);
        }
        off+=len+1;
    }
    require(off==base_corpus.size,"offset mismatch");
    U state=seed*10007ULL+13ULL;
    int touched=0,run=0,near=0;
    std::unordered_set<size_t> touched_id;
    for(int i=0;i<steps*16;i++) {
        size_t x=next(state)%(base_corpus.size-1026);
        for(auto [a,b]:bad)if(x<b && x+1025>a) {
            ++touched;touched_id.insert(a);
            string t=compact({base_corpus.p+std::max(x,a),std::min(x+1025,b)-std::max(x,a)});
            run+=g.long_run(t,&direct);near+=g.similar(t,&direct);break;
        }
    }
    cout<<"steps "<<steps<<" seed "<<seed<<" windows "<<steps*16<<" flagged_records "<<bad.size()
        <<" sampled_records "<<touched_id.size()<<" sampled_windows_touching "<<touched
        <<" sampled_run512 "<<run<<" sampled_near "<<near<<"\n";
    std::ofstream report(path+"flags_"+std::to_string(steps)+"_"+std::to_string(seed)+".csv");
    report<<"split,file,flagged,observed\n";
    offsets.push_back(g.text.size());
    for(int j=0;j<2;++j) {
        int nf=0,nd=0;string split=j?"test":"val";
        for(size_t i=offsets[j];i<offsets[j+1];++i) {
            nf+=flagged.count(i);nd+=direct.count(i);
            report<<split<<","<<i-offsets[j]<<","<<flagged.count(i)<<","<<direct.count(i)<<"\n";
        }
        cout<<split<<" protected "<<offsets[j+1]-offsets[j]<<" connected_to_flagged "<<nf<<" directly_observed "<<nd<<"\n";
    }
}


// Unused, whitespace-screened targets for replication of the subset experiment.
#define V6_IMPORT
#include "../v6/corpus.cpp"
#include <set>
#include <random>
#include <sstream>
struct ChallengeDoc {size_t id,start,len;string source,hash;};
int main(int argc,char **argv){
    require(argc==2,"challenge DEST_PREFIX");
    const string root=argv[1];
    Mapping corpus("data/blood_train_v5.bin"),trained("runs/v8/data/train.bin");
    std::ifstream manifest("runs/v6/corpus/manifest.tsv"),rows("runs/v8/data/train.csv");
    string line;getline(manifest,line);getline(rows,line);
    vector<ChallengeDoc> docs;std::set<size_t> seen;
    for(ChallengeDoc d;manifest>>d.start>>d.len>>d.source>>d.hash;){
        d.id=docs.size();docs.push_back(d);
    }
    vector<U> index;
    for(size_t n=0;getline(rows,line);n++){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream in(line);
        size_t id,pos;int f,k;string hash;
        require(bool(in>>f>>id>>pos>>k>>hash),"csv parse");
        require(seen.insert(id).second && pos+129<=corpus.size,"repeated id");
        require((n+1)*129<=trained.size,"span bounds");
        auto s=S(trained.p+n*129,129);
        require(s==S(corpus.p+pos,129) && digest(s)==hash,"training provenance");
        auto packed=compact(s);
        windows<64>(packed,[&](U h,int){index.push_back(h);return false;});
    }
    require(seen.size()==18000&&docs.size()>seen.size(),"training count");
    std::sort(index.begin(),index.end());
    std::mt19937_64 rand(202612272120ULL);
    for(size_t i=docs.size();i>=2;i--)std::swap(docs[i-1],docs[rand()%i]);
    std::ofstream spans(root+".bin",std::ios::binary),ids(root+".csv");
    ids<<"file,group,offset,sha256,compact_sha256\n";
    int used[2]={},shorter[2]={},dup[2]={},shared[2]={};
    std::set<string> accepted;
    for(const auto &d:docs){
        int g=d.source=="pr";
        require(g||d.source=="base","unknown group");
        if(used[g]==512 || seen.count(d.id))continue;
        auto src=body(S(corpus.p+d.start,d.len));
        if(src.size()<257)continue;
        require(digest(src)==d.hash,"input hash");
        auto v=src.substr(128+rand()%(src.size()-256),129);
        string s=compact(v);
        if(s.size()<64){shorter[g]++;continue;}
        if(windows<64>(s,[&](U h,int){return std::binary_search(index.begin(),index.end(),h);})){
            shared[g]++;continue;
        }
        auto hash=digest(s);
        if(!accepted.insert(hash).second){dup[g]++;continue;}
        spans.write(v.data(),v.size());
        ids<<d.id<<","<<d.source<<","<<(v.data()-corpus.p)<<","<<digest(v)<<","<<hash<<"\n";
        if(++used[g]==512&&used[1-g]==512)break;
    }
    ids.close();spans.close();
    require(used[0]==512&&used[1]==512&&ids.good()&&spans.good(),"incomplete challenge");
    for(int i=0;i<2;i++)cout<<(i?"addition":"base")<<" n="<<used[i]<<" too_short="<<shorter[i]
                            <<" shared64="<<shared[i]<<" duplicate="<<dup[i]<<"\n";
}

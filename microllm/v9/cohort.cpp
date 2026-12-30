// Build optimization data and a private confirmation panel from the audited
// local archive. Numeric file IDs and hashes only in the manifest.
#define V6_IMPORT
#include "../v6/corpus.cpp"
#include <sstream>
struct Doc9 {size_t start,len;string source,sha;};
struct Row9 {size_t id,at;string compact_sha;bool shared32=false;};
struct Shingles9 {
    vector<U> small,big;
    void add(S s){
        windows<32>(s,[&](U h,int){small.push_back(h);return false;});
        windows<64>(s,[&](U h,int){big.push_back(h);return false;});
    }
    void sort9(){
        std::sort(small.begin(),small.end());
        std::sort(big.begin(),big.end());
    }
    bool seen(S s,int k)const{
        const auto&v=k==64?big:small;
        auto test=[&](U h,int){return std::binary_search(v.begin(),v.end(),h);};
        return k==64?windows<64>(s,test):windows<32>(s,test);
    }
};
int main(int argc,char**argv) {
    require(argc==2,"usage: cohort NEW_DIR");
    const fs::path out=argv[1];
    require(fs::create_directory(out),"output already exists");
    Mapping src("data/blood_train_v5.bin");
    std::ifstream mf("runs/v6/corpus/manifest.tsv");
    vector<Doc9> docs;
    string line;
    getline(mf,line);
    size_t next=0;
    for(Doc9 d;mf>>d.start>>d.len>>d.source>>d.sha;){
        require(d.start==next && next+d.len<src.size && !src.p[next+d.len],"bad manifest");
        next+=d.len+1;docs.push_back(d);
    }
    require(next==src.size,"incomplete map");
    std::mt19937_64 gen(202612280153ULL);
    auto shuffle=[&](auto &v){for(size_t i=v.size();i>1;i--)std::swap(v[i-1],v[gen()%i]);};
    std::unordered_set<string> seenBodies,canon;
    Shingles9 train;
    vector<Row9> extra,rows,held;
    auto check=[&](size_t id,size_t at){
        auto &d=docs.at(id);
        auto raw=S(src.p+d.start,d.len),s=body(raw);
        require(digest(s)==d.sha && at>=size_t(s.data()-src.p)+128 && at+129<=size_t(s.data()-src.p)+s.size(),"body provenance");
        return S(src.p+at,129);
    };
    auto dump=[&](string name,const vector<Row9>& r){
        std::ofstream bin(out/(name+".bin"),std::ios::binary), csv(out/(name+".csv"));
        csv<<"file,group,offset,sha256,compact_sha256,shared32,body_sha256\n";
        std::map<string,int> counts;
        for(auto &v:r){
            auto s=S(src.p+v.at,129);
            auto &d=docs[v.id];
            require(s.find('\0')==S::npos&&digest(compact(s))==v.compact_sha,"span");
            bin.write(s.data(),129);
            csv<<v.id<<","<<d.source<<","<<v.at<<","<<digest(s)<<","<<v.compact_sha
               <<","<<int(v.shared32)<<","<<d.sha<<"\n";
            counts[d.source]++;
            if(v.shared32)counts[d.source+"_shared32"]++;
        }
        bin.close();csv.close();require(bin.good()&&csv.good(),"output");
        cout<<name<<" rows="<<r.size();for(auto const& [k,n]:counts)cout<<" "<<k<<"="<<n;cout<<std::endl;
    };
    for(string prefix:{"runs/v8/data/train","runs/v8/challenge"}){
        bool old=prefix=="runs/v8/data/train";
        Mapping b(prefix+".bin");
        std::ifstream f(prefix+".csv");getline(f,line);
        size_t n=0;
        while(getline(f,line)){
            std::replace(line.begin(),line.end(),',',' ');
            std::istringstream row(line);
            int a;size_t id,at;string sha,source,hash;
            if(old) require(bool(row>>a>>id>>at>>a>>sha),"old train csv");
            else require(bool(row>>id>>source>>at>>sha>>hash),"old screen csv");
            auto s=check(id,at);
            require(digest(s)==sha && (n+1)*129<=b.size && s==S(b.p+n*129,129),"old data mismatch");
            auto norm=compact(s);
            auto h=digest(norm);
            seenBodies.insert(docs[id].sha);canon.insert(h);train.add(norm);
            if(old && n<16000)rows.push_back({id,at,h});
            n++;
        }
        require(n==(old?18000:1024) && n*129==b.size,"old panel incomplete");
    }
    for(const char *split:{"val","test"}){
        Mapping b(string("runs/v8/data/")+split+".bin");
        for(size_t i=0;i<b.size;i+=129){
            require(i+129<=b.size,"old eval size");
            auto norm=compact(S(b.p+i,129));canon.insert(digest(norm));train.add(norm);
        }
    }
    vector<size_t> order(docs.size());
    for(size_t i=0;i<docs.size();i++) order[i]=i;
    auto propose=[&](bool eval){
        size_t count[2]={},shorter=0,shared=0,reused=0;
        const size_t goal[2]={eval?1024u:106500u,eval?1024u:5500u};
        shuffle(order);
        for(size_t id:order){
            auto &d=docs[id];bool g=d.source=="pr";
            require(g||d.source=="base","group");
            if(count[g]==goal[g]||seenBodies.count(d.sha))continue;
            auto b=body(S(src.p+d.start,d.len));if(b.size()<257)continue;
            size_t at=b.data()-src.p+128+gen()%(b.size()-256);
            auto s=check(id,at);string norm=compact(s);string h=digest(norm);
            if(norm.size()<(eval?64:40)){shorter++;continue;}
            if(canon.count(h)){reused++;continue;}
            if(eval&&train.seen(norm,64)){shared++;continue;}
            canon.insert(h);seenBodies.insert(d.sha);count[g]++;
            if(eval)held.push_back({id,at,h,train.seen(norm,32)});
            else {extra.push_back({id,at,h});train.add(norm);}
            if(count[0]==goal[0]&&count[1]==goal[1])break;
        }
        cout<<"eval="<<eval<<" count="<<count[0]<<"+"<<count[1]<<" too_short="<<shorter
            <<" reused="<<reused<<" shared64="<<shared<<std::endl;
        require(count[0]==goal[0]&&count[1]==goal[1],"incomplete sample");
    };
    propose(false);
    rows.insert(rows.end(),extra.begin(),extra.end());shuffle(rows);
    require(rows.size()==128000,"optimizer rows");dump("expanded",rows);
    train.sort9();propose(true);
    require(held.size()==2048,"confirmation rows");shuffle(held);dump("confirm",held);
}

// Build identical 129-byte examples for implicit memory and SGD, 128 labels
// per file. Keep provenance by numeric ID and hash, never by source text.
#define V6_IMPORT
#include "../v6/corpus.cpp"
#include <sstream>
#include <set>
#include <map>
constexpr size_t T8=128,ROW=T8+1;
static uint64_t state8=0xc0dec0deULL;
static uint64_t random8(){
    auto z=(state8+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}
struct Entry8{size_t id,start,len;string group,sha;};
static std::set<string> eval_windows,trained,records;
static void save8(std::ofstream &out,std::ofstream &csv,int fold,size_t file,size_t offset,int slot,S row){
    require(row.size()==ROW&&row.find('\0')==S::npos,"invalid row");
    out.write(row.data(),ROW);
    csv<<fold<<","<<file<<","<<offset<<","<<slot<<","<<digest(row)<<"\n";
}
int main(int argc,char**argv){
    require(argc==2,"cohort NEW_DIRECTORY");string dir=argv[1];
    require(std::filesystem::create_directory(dir),"refusing to overwrite cohort");
    for(string name:{"val","test"}){
        string file="data/blood_"+name+".bin";Mapping bits(file.c_str());
        std::ofstream out(dir+"/"+name+".bin",std::ios::binary),csv(dir+"/"+name+".csv");
        csv<<"fold,file,offset,slot,sha256\n";
        size_t id=0,n=0,f=0;
        bits.docs([&](S raw){
            // Keep trailing whitespace in evaluation, exactly as windows.h does.
            S x=body(raw);
            if(!x.empty())x=raw.substr(x.data()-raw.data());
            if(x.size()>2*T8){
                int slots=(int)((x.size()-T8-1)/T8),keep=std::min(4,slots);
                for(int j=0;j<keep;j++){
                    int k=keep==1?(slots-1)/2:j*(slots-1)/(keep-1);
                    auto row=x.substr((size_t)(k+1)*T8,ROW);
                    save8(out,csv,-1,id,row.data()-bits.p,k,row);
                    eval_windows.insert(digest(row));++n;
                }
                ++f;
            }
            id++;
        });
        out.close();csv.close();require(out.good()&&csv.good(),"evaluation write");
        cout<<name<<" files="<<f<<" rows="<<n<<" labels="<<n*T8<<"\n";
    }
    Mapping m("data/blood_train_v5.bin");
    std::ifstream manifest("runs/v6/corpus/manifest.tsv");
    vector<Entry8> ids;string header;getline(manifest,header);
    size_t cursor=0;
    for(Entry8 v;manifest>>v.start>>v.len>>v.group>>v.sha;){
        require(v.start==cursor && v.start+v.len<m.size && !m.p[v.start+v.len],"invalid map");
        cursor+=v.len+1;v.id=ids.size();ids.push_back(v);
    }
    require(cursor==m.size,"manifest coverage");
    for(size_t n=ids.size();n>1;--n)std::swap(ids[n-1],ids[random8()%n]);
    std::ofstream out(dir+"/train.bin",std::ios::binary),csv(dir+"/train.csv");
    csv<<"fold,file,offset,slot,sha256\n";
    size_t n=0,skip=0,equal=0;
    std::map<string,int> nmap;
    for(auto &v:ids){
        S x=body({m.p+v.start,v.len});
        if(x.size()<=2*T8)continue;
        if(!records.insert(v.sha).second){skip++;continue;}
        require(digest(x)==v.sha,"metadata mismatch");
        size_t at=T8+random8()%(x.size()-2*T8);S row=x.substr(at,ROW);
        string sha=digest(row);
        if(eval_windows.count(sha)){equal++;continue;}
        if(!trained.insert(sha).second){skip++;continue;}
        int fold=(int)(n/8000);
        save8(out,csv,fold,v.id,row.data()-m.p,-1,row);
        nmap[std::to_string(fold)+"_"+v.group]++;
        if(++n==18000)break;
    }
    out.close();csv.close();require(n==18000 && out.good()&&csv.good(),"training write");
    cout<<"train=16000 (2 x 8000), spare=2000, repeated records or spans skipped="<<skip<<", matches against scored windows skipped="<<equal<<"\n";
    for(auto &v:nmap)cout<<v.first<<" "<<v.second<<"\n";
}

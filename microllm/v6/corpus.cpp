// CPU-only offline filter. No evaluation target, source text or path enters the report.
// Compile from microllm with make -f v6/Makefile corpus.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <openssl/sha.h>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace fs = std::filesystem;
using namespace std::literals;
using std::string;
using S = std::string_view;
using U = uint64_t;
using std::vector;
using std::cout;
void require(bool ok, const char* m) { if (!ok) throw std::runtime_error(m); }
struct Mapping {
    const char* p;
    size_t size;
    explicit Mapping(const fs::path& file) : size(fs::file_size(file)) {
        int fd = open(file.c_str(), O_RDONLY|O_NOFOLLOW);
        require(fd >= 0 && size > 0, "missing or empty input");
        p = (const char*) mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        require(p != MAP_FAILED, "mmap");
    }
    ~Mapping() { munmap((void*)p,size); }
    Mapping(const Mapping&) = delete;
    template<class Fn> void docs(Fn f) const {
        for(size_t i=0; i<size;) {
            auto q=(const char*)memchr(p+i,0,size-i);
            auto j=q?size_t(q-p):size;
            if(i<j) f(S{p+i,j-i});
            i=j+1;
        }
    }
};
string digest(S s) {
    unsigned char d[SHA256_DIGEST_LENGTH];
    require(SHA256((const unsigned char*)s.data(),s.size(),d)!=nullptr,"sha256");
    const char* h="0123456789abcdef";
    string r;
    r.reserve(64);
    for(auto b:d) { r+=h[b>>4]; r+=h[b&15]; }
    return r;
}
S body(S s) {
    while(true) {
        auto a=s.find_first_not_of(" \t\r\n");
        if(a==S::npos) return {};
        s.remove_prefix(a);
        if(s.substr(0,9)!="// file: " && s.substr(0,9)!="// repo: ")break;
        auto l=s.find('\n');
        if(l==S::npos)return {};
        s.remove_prefix(l+1);
    }
    return s.substr(0,s.find_last_not_of(" \t\r\n")+1);
}
string compact(S s) {
    string r(s.size(),'\0');
    size_t i=0;
    for(char b:s) if(b!=' ' && b!='\t' && b!='\r' && b!='\n')r[i++]=b;
    r.resize(i); return r;
}
bool valid_utf8(S s) {
    for(size_t j=0;j<s.size();) {
        auto b=(uint8_t)s[j++];
        if(b < 0x80) {
            if((b<32 && b!=9 && b!=10 && b!=13) || b==127)return false;
            continue;
        }
        int n=b>=0xc2 && b<=0xdf?1:b>=0xe0 && b<=0xef?2:b>=0xf0 && b<=0xf4?3:0;
        if(!n || j+n>s.size())return false;
        auto u=(uint8_t)s[j];
        if((b==0xe0 && u<0xa0)||(b==0xed && u>=0xa0)||(b==0xf0 && u<0x90)||(b==0xf4 && u>=0x90))return false;
        while(n--) if(((uint8_t)s[j++]&192)!=128)return false;
    }
    return true;
}
// Unsigned rolling polynomial only indexes candidates. Verify long runs byte for byte.
constexpr U base=0x9E3779B185EBCA87ULL;
constexpr U power(int n) { U p=1; while(n--)p*=base; return p; }
template<int K,class F> bool windows(S s,F f) {
    if(s.size()<K)return false;
    const uint8_t* p=(const uint8_t*)s.data();
    U h=0;
    for(int i=0;i<K;i++)h=h*base+p[i];
    if(f(h,0))return true;
    for(size_t j=K;j<s.size();j++) {
        h=h*base+p[j]-power(K)*p[j-K];
        if(f(h,j-K+1))return true;
    }
    return false;
}
template<int K,int SHIFT> vector<U> anchors(S s) {
    vector<U> a;
    windows<K>(s,[&](U h,size_t){if(!(h>>(64-SHIFT)))a.push_back(h);return false;});
    sort(a.begin(),a.end());
    a.erase(std::unique(a.begin(),a.end()),a.end());return a;
}
// Every common run of 512 non-space bytes covers a 256-aligned 256-byte seed
// on the protected side. Check in both directions, even across a chunk boundary.
struct Guard {
    static constexpr int K=256, B=1<<18;
    struct Hit { U h; int doc,offset,next; };
    vector<int> bucket=vector<int>(B,-1);
    vector<Hit> hits;
    vector<string> text;
    std::unordered_set<string> exact, normalized;
    std::unordered_map<U,vector<int>> near;
    vector<int> counts,den;
    void index(S raw) {
        auto d=body(raw);require(!d.empty(),"empty protected body");
        exact.insert(digest(d));
        int id=text.size();
        text.push_back(compact(d)); const auto& t=text.back();
        normalized.insert(digest(t));
        windows<K>(t,[&](U h,int pos){
            if(!(pos%K)) {
                auto& v=bucket[h>>(64-18)];
                hits.push_back({h,id,pos,v});v=(int)hits.size()-1;
            }
            return false;
        });
        auto a=anchors<32,5>(t);
        for(U h:a) near[h].push_back(id);
        den.push_back((int)a.size());counts.push_back(0);
    }
    bool long_run(S t, std::unordered_set<int>* which=nullptr)const {
        bool found=false;
        windows<K>(t,[&](U h,size_t i){
            for(int j=bucket[h>>(64-18)];j>=0;j=hits[j].next) {
                const Hit& v=hits[j];if(v.h!=h)continue;
                const auto& r=text[v.doc];size_t p=v.offset;
                if(memcmp(t.data()+i,r.data()+p,K))continue;
                size_t a=0,b=K;
                while(a<K && a<i && a<p && t[i-1-a]==r[p-1-a])a++;
                while(a+b<2*K && i+b<t.size() && p+b<r.size() && t[i+b]==r[p+b])b++;
                if(a+b>=2*K) {
                    found=true;
                    if(!which)return true;
                    which->insert(v.doc);
                }
            }
            return false;
        });
        return found;
    }
    bool similar(S t,std::unordered_set<int>* which=nullptr) {
        auto a=anchors<32,5>(t);
        vector<int> touched;
        for(U h:a) {
            auto p=near.find(h);if(p==near.end()||p->second.size()>32)continue;
            for(int id:p->second)if(!counts[id]++)touched.push_back(id);
        }
        bool res=false;
        for(int i:touched) {
            int n=std::min((int)a.size(),den[i]);
            if(counts[i]>=4 && 2*counts[i]>=n) {
                res=true;
                if(which)which->insert(i);
            }
            counts[i]=0;
        }
        return res;
    }
    string check(const string& sha,const string& norm,S t) {
        if(exact.count(sha))return "eval_sha";
        if(normalized.count(norm))return "eval_compact_sha";
        if(long_run(t))return "eval_run512";
        return similar(t)?"eval_near":"";
    }
};
// Compact open-addressed set for 1-in-128 sampled train-only 64-byte anchors.
struct Seen {
    vector<U> keys=vector<U>(1<<25);
    size_t used=0;
    U& slot(U k) {
        auto i=size_t((k*base)>>39);
        while(keys[i] && keys[i]!=k+1)i=(i+1)&(keys.size()-1);
        return keys[i];
    }
    void add(const vector<U>& a) {
        for(U h:a) { U& v=slot(h); if(!v){v=h+1;used++;} }
        require(used<keys.size()*0.85,"anchor table full");
    }
};
struct Stats {
    size_t docs=0, bytes=0;
    void add(size_t n) { docs++;bytes+=n; }
};
void selftest() {
    require(body(" \n// file: A\n// repo: B\n hello  \r\n")=="hello","header strip");
    require(compact("  a\tbc\r\n")=="abc","compact");
    require(!valid_utf8("\xf0\x80\x80\x80") && !valid_utf8("a\0b"sv) && valid_utf8("π"),"UTF-8");
    std::mt19937_64 rng(0);string s;for(int i=0;i<2048;i++)s+=char('!'+rng()%80);
    Guard g;g.index(s);
    for(int i=0;i<256;i++) {
        string r="#####"+s.substr(i+1,512)+"$$$$$";require(g.long_run(r),"offset");
        require(!g.long_run(s.substr(i+1,511)),"511");
    }
    string n=s;
    for(size_t i=10;i<n.size();i+=187)n[i]=' ';
    require(!g.long_run(n)&&g.similar(n),"near");
    require(!g.similar(string(2048,'*')),"unrelated");
    require(g.check(digest(s),digest(s),s)=="eval_sha","exact");
    require(g.check(digest("\n"+s),digest(s),s)=="eval_compact_sha","space");
    cout<<"selftest ok\n";
}
struct Doc { S bytes; string sha; bool fresh; };
struct Corpus {
    Guard guard;
    Seen train;
    std::unordered_map<string,bool> represented;
    vector<Doc> docs;
    std::vector<string> pr;
    std::map<string,Stats> stats;
    std::ofstream decisions;
    size_t generated=0, gen_bytes=0, total=0,nbytes=0;
    explicit Corpus(const fs::path& out) :decisions(out/"audit.tsv") {
        decisions.exceptions(std::ios::badbit | std::ios::failbit);
        decisions<<"group\tsha256_body\tsha256_compact\tbytes\tdistinct64\tprevious64\tdecision\n";
    }
    void consider(S raw, bool fresh, S rel={}) {
        S d=body(raw);
        string t=compact(d),sha=digest(d),norm=digest(t),reason;
        size_t n=raw.size();
        if(fresh) {
            total++;nbytes+=n;
            auto first=d.substr(0,768);
            string pref(first);
            for(char& b:pref)if(b>='A' && b<='Z')b+=32;
            if(pref.find("generated")!=S::npos||pref.find("generator")!=S::npos||pref.find("do not edit")!=S::npos){
                generated++;gen_bytes+=n;
            }
            if(!valid_utf8(raw)||!valid_utf8(rel)||rel.find_first_of("\n\r")!=S::npos)reason="invalid";
            else if(d.size()<128 || (d.substr(0,10)!="namespace " && d.find("\nnamespace ")==S::npos))reason="no_namespace_or_short";
        }
        if(d.empty())reason="empty";
        if(reason.empty())reason=guard.check(sha,norm,t);
        size_t hits=0;
        vector<U> a;
        auto p=represented.find(norm);
        if(reason.empty() && p!=represented.end()) {
            if(fresh)reason=p->second?"same_pr":"same_base";
            else reason="base_repeat";
        }
        if(reason.empty()) {
            a=anchors<64,7>(t);
            if(fresh) {
                for(auto h:a)hits+=train.slot(h)!=0;
                if(a.size()>=8 && 10*hits>=9*a.size())reason="train_covered90";
            }
        }
        if(reason.empty()) {
            reason="keep";
            train.add(a);represented[norm]=fresh;
        }
        if(reason=="keep" || reason=="base_repeat") {
            if(fresh) {
                string s="// repo: alchemy-run/distilled\n// file: "+string(rel)+"\n";
                s.append(raw); if(s.back()!='\n')s+='\n';
                pr.push_back(std::move(s)); raw=pr.back();
            }
            docs.push_back({raw,sha,fresh});
        }
        string group=fresh?"pr":"base";
        stats[group+"."+reason].add(n);
        decisions<<group<<"\t"<<sha<<"\t"<<norm<<"\t"<<n<<"\t"<<a.size()<<"\t"<<hits<<"\t"<<reason<<"\n";
    }
    void write(const fs::path& out,const fs::path& target) {
        require(!fs::exists(target) && !fs::exists(target.string()+".partial"),"existing corpus or partial, refusing overwrite");
        std::mt19937_64 rng(4025);
        for(size_t i=docs.size();i>1;--i)std::swap(docs[i-1],docs[rng()%i]);
        fs::path tmp=target.string()+".partial";
        std::ofstream binary(tmp,std::ios::binary),manifest(out/"manifest.tsv");
        binary.exceptions(std::ios::badbit | std::ios::failbit);
        manifest.exceptions(std::ios::badbit | std::ios::failbit);
        manifest<<"start\tlength\tgroup\tsha256_body\n";
        size_t offset=0,added=0;
        for(const auto& d:docs) {
            binary.write(d.bytes.data(),d.bytes.size());binary.put(0);
            manifest<<offset<<"\t"<<d.bytes.size()<<"\t"<<(d.fresh?"pr":"base")<<"\t"<<d.sha<<"\n";
            offset+=d.bytes.size()+1;
            if(d.fresh)added+=d.bytes.size()+1;
        }
        binary.close();manifest.close();
        Mapping check(tmp);
        size_t i=0;check.docs([&](S raw){
            require(i<docs.size() && raw==docs[i].bytes && digest(body(raw))==docs[i].sha,"packed document mismatch");
            i++;
        });
        require(check.size==offset && i==docs.size() && added && offset>added,"packed size");
        cout<<"packed "<<i<<" "<<offset<<"\npr_in_pack "<<pr.size()<<" "<<added<<"\nsha256 "<<digest({check.p,check.size})<<"\n";
        fs::rename(tmp,target);
    }
};
#ifndef V6_IMPORT
int main(int argc,char**argv)try {
    selftest();
    if(argc==1)return 0;
    require(argc==3, "usage: corpus OUTPUT_DIRECTORY DESTINATION_BIN");
    fs::path out=argv[1],target=argv[2];
    require(!fs::exists(target),"destination exists");
    require(fs::create_directories(out),"new output directory required");
    Corpus c(out);
    for(const char* name:{"data/blood_val.bin","data/blood_test.bin"}) {
        Mapping m(name);
        size_t k=c.guard.text.size();
        m.docs([&](S raw){c.guard.index(raw);});
        cout<<name<<" "<<c.guard.text.size()-k<<" "<<m.size<<" "<<digest({m.p,m.size})<<std::endl;
    }
    Mapping base_corpus("data/blood_train_v3.bin");
    cout<<"base_input_bytes "<<base_corpus.size<<" "<<digest({base_corpus.p,base_corpus.size})<<std::endl;
    base_corpus.docs([&](S s){c.consider(s,false);});
    cout<<"base_retained "<<c.docs.size()<<" anchors "<<c.train.used<<std::endl;
    vector<fs::path> paths;
    const fs::path root="data/blood_pr4025/blood";
    require(!fs::is_symlink(root),"unexpected symlink");
    for(const auto& e:fs::recursive_directory_iterator(root)) {
        require(!e.is_symlink(),"unexpected symlink");
        if(e.is_regular_file() && e.path().extension()==".blood")paths.push_back(e.path());
    }
    sort(paths.begin(),paths.end());c.pr.reserve(paths.size());
    string sources;
    for(const auto& f:paths) {
        Mapping m(f); S s{m.p,m.size};
        string rel=f.lexically_relative(root).generic_string();
        sources+=digest(rel)+digest(s);
        c.consider(s,true,rel);
    }
    c.decisions.close();
    cout<<"pr_input "<<c.total<<" "<<c.nbytes<<" "<<digest(sources)<<"\ngeneration_indicator "<<c.generated<<" "<<c.gen_bytes<<"\n";
    require(c.total==11067 && c.nbytes==957424371,"PR inventory changed");
    for(const auto& [key,st]:c.stats)cout<<key<<" "<<st.docs<<" "<<st.bytes<<"\n";
    cout<<std::flush;
    c.write(out,target);
} catch(...) { std::cerr<<"audit failed, no output promoted\n"; return 1; }
#endif


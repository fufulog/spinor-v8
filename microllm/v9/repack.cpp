// Compile a user's private flat row store, or a strict range for cross-fit.
// A record has exactly 129 non-NUL bytes. No padding or joining of records.
#include "archive_core.h"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits.h>
#include <memory>
#include <sys/stat.h>
static long number(const char *s){
    char *end=nullptr;errno=0;long n=strtol(s,&end,10);
    if(errno||*end||end==s||n<0||n>1000000){
        fprintf(stderr,"invalid record index\n");exit(2);
    }
    return n;
}
int main(int argc,char **argv){
    if(argc!=3 && argc!=5){
        fputs("repack INPUT.bin NEW.fm [FIRST_RECORD RECORD_COUNT]\n",stderr);
        return 2;
    }
    auto close_file=[](FILE *f){fclose(f);};
    std::unique_ptr<FILE,decltype(close_file)> in(fopen(argv[1],"rb"),close_file);
    if(!in){perror(argv[1]);return 1;}
    if(access(argv[2],F_OK)==0 || errno!=ENOENT || strlen(argv[2])>=455){
        fputs("output must be a new, short path\n",stderr);return 2;
    }
    FILE *f=in.get();
    if(fseek(f,0,SEEK_END))return 2;
    long n=ftell(f);
    if(n<129||n%129){fputs("expected an integral number of 129-byte rows\n",stderr);return 2;}
    long start=argc==5?number(argv[3]):0,rows=argc==5?number(argv[4]):n/129;
    if(rows<1||rows>1000000||start+rows>n/129 || fseek(f,start*129,SEEK_SET)){
        fputs("bad source range\n",stderr);return 2;
    }
    vector<uint8_t> x(rows*129);
    if(fread(x.data(),1,x.size(),f)!=x.size() || memchr(x.data(),0,x.size())){
        fputs("short read or reserved NUL in source\n",stderr);return 2;
    }
    umask(0077);
    build(x.data(),(uint32_t)rows,argv[2]);
    return 0;
}

// Stand-alone binary RLS daughter. Contract for this model revision only.
// Identifiers detect incompatible or accidentally corrupted inputs. This
// unsigned format requires a trusted local source.
#pragma once
#include <openssl/sha.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
typedef unsigned char Hash6[32];
typedef struct {
    char magic[8];
    uint32_t bytes,count,version,encoding;
    Hash6 model,source;
} DaughterHeader;
typedef struct {
    DaughterHeader header;
    VMemory payload;
    Hash6 digest;
} VDaughter;
_Static_assert(sizeof(VMemory)==65536 && sizeof(DaughterHeader)==88 && sizeof(VDaughter)==65656,"binary daughter layout");
_Static_assert(offsetof(VState,memory)%16==0,"aligned PCG vector loads");
static void filehash6(const char *file,Hash6 out) {
    int fd=open(file,O_RDONLY);struct stat st;
    if(fd<0||fstat(fd,&st)||st.st_size<=0){perror(file);exit(1);}
    void *data=mmap(NULL,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);if(data==MAP_FAILED){perror("mmap");exit(1);}
    if(!SHA256(data,st.st_size,out))abort();
    munmap(data,st.st_size);close(fd);
}
static int validate6(const VDaughter *d,const Hash6 model){
    Hash6 sum;
    if(!SHA256((const unsigned char*)d,offsetof(VDaughter,digest),sum))return 0;
    return !memcmp(d->header.magic,"SRLS16\0",8) && d->header.version==1 &&
           d->header.encoding==0x01020304 && d->header.bytes>=17 &&
           d->header.count==((d->header.bytes-1)/16)*16 &&
           !memcmp(model,d->header.model,32) && !memcmp(sum,d->digest,32);
}
static int store6(const char *file,const VDaughter *d){
    FILE *f=fopen(file,"wbx");if(!f)return 0;
    int n=fwrite(d,sizeof *d,1,f);
    return fclose(f)==0 && n==1;
}
static int load6(const char *file,VDaughter *d,const Hash6 model) {
    FILE *f=fopen(file,"rb");if(!f)return 0;
    int ok=fread(d,sizeof *d,1,f)==1 && fgetc(f)==EOF && !ferror(f);
    fclose(f);
    return ok && validate6(d,model);
}
static void compile6(VEngine *e,const uint8_t *p,int len,VDaughter *d,const Hash6 model) {
    assert(len>=17 && len<INT32_MAX-16);
    vreset(e,1);vprefill(e,p,len,16);
    int hdr[4];
    vout(e,hdr,e->s,16);
    assert(hdr[0]==len && (hdr[1]==0||hdr[1]==1) && hdr[2]==1 && hdr[3]==(len-1)/16*16);
    d->header=(DaughterHeader){.magic="SRLS16",.bytes=len,.count=hdr[3],.version=1,.encoding=0x01020304};
    memcpy(d->header.model,model,32);
    SHA256(p,len,d->header.source);
    vout(e,&d->payload,VS_PTR(e,memory)+hdr[1]*sizeof(VMemory),sizeof(VMemory));
    SHA256((const unsigned char*)d,offsetof(VDaughter,digest),d->digest);
    assert(validate6(d,model));
}
// The caller validates once before caching. Start a fresh backbone context,
// or use the frozen-only swap operation below to retain current local state.
static void install6(VEngine *e,const VDaughter *d,int live) {
    vreset(e,live?1:2);
    CU_CHK(FC.cuMemcpyHtoDAsync(VS_PTR(e,memory),&d->payload,sizeof(VMemory),e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}
static void swap_frozen6(VEngine *e,const VDaughter *d){
    int hdr[4];vout(e,hdr,e->s,16);
    assert(hdr[1]==0 && hdr[2]==2);
    CU_CHK(FC.cuMemcpyHtoDAsync(VS_PTR(e,memory),&d->payload,sizeof(VMemory),e->stream));
    CU_CHK(FC.cuStreamSynchronize(e->stream));
}


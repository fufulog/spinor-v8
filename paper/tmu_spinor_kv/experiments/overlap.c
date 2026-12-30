/* Exact block-presence audit. The table filters candidate positions. Only full
   byte comparison records a hit. A 127-byte carry preserves boundary matches. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
enum { N=36, BS=128, LEN=8192, NP=N*64, HASH=1<<20, CHUNK=1<<22 };
static unsigned char sample[N][LEN], buf[CHUNK+BS], skip[HASH], hit[NP];
static int head[HASH], nextkey[NP], offsets[N];
static unsigned key(const unsigned char *p) {
    uint64_t z; memcpy(&z,p,8);
    return (unsigned)((z*UINT64_C(11400714819323198485))>>44);
}
static void index_samples(void){
    memset(skip,BS-7,sizeof skip);
    memset(head,255,sizeof head);
    for (int i=0;i<NP;i++){
        unsigned char *s=sample[i/64]+BS*(i%64);
        for(int j=0;j<=BS-8;j++){
            unsigned h=key(s+j);
            if(skip[h]>BS-8-j)skip[h]=(unsigned char)(BS-8-j);
        }
        unsigned h=key(s+BS-8);
        nextkey[i]=head[h]; head[h]=i;
    }
}
static void scan(const char *label,const char *path) {
    FILE *f=fopen(path,"rb"); assert(f);
    size_t carry=0;
    memset(hit,0,sizeof hit);
    for(;;){
        size_t got=fread(buf+carry,1,CHUNK,f);
        if(!got){assert(!ferror(f)); break;}
        size_t n=got+carry;
        for(size_t pos=0;pos+BS<=n;){
            unsigned h=key(buf+pos+BS-8);
            if(skip[h]){pos+=skip[h];continue;}
            for(int i=head[h];i!=-1;i=nextkey[i]){
                if(!hit[i] && !memcmp(sample[i/64]+BS*(i%64),buf+pos,BS))hit[i]=1;
            }
            pos++;
        }
        carry=(n<BS)?n:BS-1;
        memmove(buf,buf+n-carry,carry);
    }
    assert(fclose(f)==0);
    for(int k=0;k<N;k++){
        int count=0,tail=0;
        for(int j=0;j<64;j++){count+=hit[64*k+j]; if(j>=32)tail+=hit[64*k+j];}
        if(!strcmp(label,"self"))assert(count==64);
        printf("%s,%s,%d,%d,%d,%d\n",label,k<16?"primary":k<32?"stride16":"stride4",k%16,offsets[k],count,tail);
    }
}
#define DATA "../../../microllm/data/"
int main(void){
    FILE *t=fopen(DATA "blood_test.bin","rb"),*w=fopen("../data/windows.tsv","r");
    assert(t&&w);
    assert(fseek(t,0,SEEK_END)==0);long size=ftell(t);assert(size>LEN*N&&size<INT32_MAX);
    for(int k=0;k<N;k++) {
        int id,z;
        if(k<16)assert(fscanf(w,"%d%d%d",&id,offsets+k,&z)==3);
        else {
            int n=k<32?16:4;
            offsets[k]=(int)((k%16)*((size-LEN)/(n-1)));
            if(offsets[k]+LEN>=size)offsets[k]=(int)(size-LEN-1);
        }
        assert(fseek(t,offsets[k],SEEK_SET)==0);
        assert(fread(sample[k],1,LEN,t)==LEN);
    }
    assert(fclose(w)==0); assert(fclose(t)==0);
    index_samples();
    puts("corpus,sample,id,offset,matched_of_64,matched_tail_of_32");
    scan("self",DATA "blood_test.bin");
    scan("long8k",DATA "blood_v8_long8k.bin");
    scan("midtrain",DATA "blood_v8_midtrain_algo.bin");
    scan("v5",DATA "blood_train_v5.bin");
    return 0;
}

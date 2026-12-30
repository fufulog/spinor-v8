#include "decode.h"
#include <assert.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static unsigned seed=481;
static uint32_t random32(void) {
    seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;
}
static void cells(const LProgram *p) {
    for(int a=0;a<256;a++) {
        int e=a&1,u=a&2,s=a&4,b=a&8,eq=a&16,r=a&32,pt=a&64,valid=a&128;
        int ref[]={e&&eq,e||(u&&eq),s&&r,b||(s&&r&&pt&&valid)};
        for(int i=0;i<4;i++) assert(p->cell[a].state[i]==ref[i]);
        for(int noise=0;noise<=16;noise++) {
            float x[4],y[4];
            for(int i=0;i<4;i++) x[i]=((a>>i)&1)+(noise?((noise-1)&(1<<i)?.04f:-.04f):0);
            LKey q={random32(),random32()},k=q;
            if(!eq) k.literal^=1u<<(random32()&31);
            if(!r) k.role^=1u<<(random32()&31);
            loop_dense(p,y,x,q,k,!!pt,!!valid);
            for(int i=0;i<4;i++) assert(fabsf(y[i]-ref[i])<2e-6);
        }
    }
    float x[4]={1,1,1,0};
    for(int a=0;a<8192;a++) {
        LKey k={random32(),random32()};
        for(int i=0;i<4;i++) x[i]+=(random32()&1)?.04f:-.04f;
        loop_dense(p,x,x,k,k,a==10,1);
        assert(fabs(x[0]-1)<2e-6 && fabs(x[1]-1)<2e-6 && fabs(x[2]-1)<2e-6 &&
            fabs(x[3]-(a>=10))<2e-6);
    }
    puts("256 transitions including all 16 noise corners and 8192 unrolled steps passed");
}
static void rename_test(const LProgram *p,LMemory *m) {
    const char *txt="let red = create()\nuse(red)\nlet blue = create()\nuse(";
    loop_reset(m);loop_prime(m,(const uint8_t*)txt,strlen(txt));
    LQuery h;
    loop_query(p,m,0,&h);assert(!h.h[10].n);
    uint32_t prev[L_WAYS][L_BUCKETS];memcpy(prev,m->heads,sizeof prev);
    for(unsigned i=0;i<5;i++) {
        loop_query(p,m,32,&h);
        assert(h.h[10].n && h.h[10].y[0]=="blue)"[i]);
        if(i==0) assert(h.h[11].n && h.h[11].y[0]=='r');
        loop_feed(m,"blue)"[i],0);
    }
    assert(!memcmp(prev,m->heads,sizeof prev));
    for(unsigned i=0;i<L_RING+100;i++) loop_feed(m,'!',0);
    loop_query(p,m,32,&h);
    for(unsigned i=0;i<L_H;i++) assert(!h.h[i].n);
    loop_reset(m);
    for(unsigned i=0;i<2*L_RING;i++) {
        loop_feed(m,1+random32()%255,1);
        if(!(i%73)) loop_query(p,m,i%33,&h);
    }
    for(unsigned i=0;i<1024;i++) {
        uint8_t v=random32();
        loop_query(p,m,32,&h);
        LQuery j;loop_query(p,m,32,&j);assert(!memcmp(&h,&j,sizeof j));
        loop_feed(m,v,1);
    }
    puts("name transport, generated isolation, rollover and deterministic replay passed");
}
static void phases(void) {
    PMemory *m=calloc(1,sizeof *m);assert(m);
    for(int i=0;i<PF_CAP+10;i++) {
        PState a={0};
        for(int j=0;j<2;j++) {
            a.mid.r[j]=(uint64_t)random32()<<32|random32();
            a.mid.i[j]=(uint64_t)random32()<<32|random32();
            a.top.r[j]=~a.mid.i[j];a.top.i[j]=a.mid.r[j];
        }
        assert(field_fidelity(&a.mid,&a.top)==16384);
        if(i>0) {
            const PKey *k=&m->row[0].mid;
            int re=0,im=0;
            for(unsigned j=0;j<128;j++) {
                int x=(int)(a.mid.r[j/64]>>(j%64)&1)*2-1,y=(int)(a.mid.i[j/64]>>(j%64)&1)*2-1;
                int u=(int)(k->r[j/64]>>(j%64)&1)*2-1,v=(int)(k->i[j/64]>>(j%64)&1)*2-1;
                re+=x*u+y*v;im+=x*v-y*u;
            }
            assert((unsigned)(re*re+im*im)/4==field_fidelity(&a.mid,k));
            assert(field_fidelity(&a.mid,k)==field_fidelity(&a.top,k));
        }
        field_store(m,&a,i%256);
    }
    PState q={0};PQuery hits;field_query(m,&q,&hits);
    PRead v;field_prepare(&hits,2,3,&v);
    for(int h=0;h<PF_H;h++) for(int j=0;j<PF_K;j++) {
        double u=(double)hits.nb[h][j].fidelity/hits.nb[h][0].fidelity;
        assert(fabs(v.w[h][j]-pow(u,4))<3e-7);
        if(j) assert(hits.nb[h][j-1].fidelity>=hits.nb[h][j].fidelity);
    }
    free(m);
    puts("phase quadrants, direct complex product and four-power weights passed");
}
static void fused(const LProgram *p,LMemory *m,const char *file) {
    LReadout *model=malloc(sizeof *model),*dup=malloc(sizeof *model);
    PMemory *mem=calloc(1,sizeof *mem);
    Daughter *d=malloc(sizeof *d);DaughterMemory *dm=malloc(sizeof *dm);
    WModel *w=malloc(sizeof *w);WMemory *wm=malloc(sizeof *wm);
    assert(model && dup && d && dm && w && wm && mem);
    assert(!loop_load(model,"runs/loop/models/joint.m3.42.bin"));
    assert(!daughter_load("runs/daughter/models/m3.spinor.42.bin",d));
    assert(!written_load("runs/written/models/m3.42.full.bin",w));
    assert(!loop_save(model,file) && !loop_load(dup,file) && !memcmp(model,dup,sizeof *dup));
    FILE *f=fopen(file,"r+b");assert(f);assert(!fseek(f,100,SEEK_SET));
    int ch=fgetc(f);assert(ch!=EOF && !fseek(f,-1,SEEK_CUR));fputc(ch^1,f);assert(!fclose(f));
    assert(loop_load(dup,file) && !memcmp(model,dup,sizeof *dup));assert(!unlink(file));
    const char *text="const MODE: u8 = 42\nfn rename(user: str) -> str { return user }\n";
    size_t n=strlen(text);
    assert(!corpus_build(file,(const uint8_t*)text,n,0));
    f=fopen(file,"rb");assert(f && !fseek(f,0,SEEK_END));
    long bytes=ftell(f);rewind(f);void *db=malloc(bytes);
    assert(db && fread(db,1,bytes,f)==(size_t)bytes);fclose(f);unlink(file);
    Corpus c;assert(!corpus_view(&c,db,bytes));CState cs;corpus_reset(&c,&cs);
    daughter_reset(dm);written_reset(wm);loop_reset(m);
    double maxerr=0;unsigned visited=0;
    for(unsigned trial=0;trial<768;trial++) {
        float z[256],mid[128],im[128],path[8];
        for(int i=0;i<256;i++) z[i]=trial%7==0?0:(float)(random32()%3000)*.01f;
        for(int i=0;i<128;i++){mid[i]=(float)(int)random32();im[i]=(float)(int)random32();}
        PState a;phase_encode(&a,128,mid,im,im,mid,z);
        LQuery q;loop_query(p,m,32,&q);PQuery pq;field_query(mem,&a,&pq);
        Decoder state={d,dm,w,wm,&c,&cs,model,&q,&pq};
        double predictions[256],dp[256],wp[256],lp[256];
        const uint8_t *pen=(const uint8_t*)"aaaaaaaabaaaaaaaabaaaaaaaa";
        Best g=decode(&state,z,pen,26,1.18f,NULL),all=decode(&state,z,pen,26,1.18f,predictions);
        assert(g.byte==all.byte && g.mass==all.mass && all.nodes==255);visited+=g.nodes;
        daughter_predict(d,dm,z,dp,NULL);
        CStat tree[256];corpus_tree(&c,&cs,tree);
        written_predict(w,wm,tree,z,dp,wp);
        loop_predict(model,&q,&pq,wp,lp);
        double sum=0;
        for(unsigned j=0;j<256;j++){sum+=predictions[j];maxerr=fmax(maxerr,fabs(predictions[j]-lp[j]));}
        assert(fabs(sum-1)<1e-12 && maxerr<2e-6);
        uint8_t y=(uint8_t)text[trial%n];
        double mass[512];
        for(unsigned j=0;j<256;j++) mass[256+j]=wp[j];
        for(int j=255;j;j--) mass[j]=mass[j*2]+mass[j*2+1];
        unsigned node=1;
        for(unsigned k=0;k<8;k++) {
            path[k]=(float)log(mass[node*2+1]/mass[node*2]);node=node*2+((y>>(7-k))&1);
        }
        LScore loss=loop_score(model,&q,&pq,path,y,.0005f);
        assert(fabs(loss.after+log(lp[y]))<1e-7);
        if(trial%17==0) {
            LInput input;PRead fld;
            field_prepare(&pq,model->rounds,model->mask>>L_H,&fld);
            loop_node(model,&q,&fld,1,0,.123,&input);
            for(unsigned j=0;j<L_H;j++) {
                const LHead *h=&q.h[j];double raw=0,total=0,peak=0;
                for(unsigned k=0;k<h->n;k++) {
                    double e=ldexp(1.,h->depth[k]);raw+=(h->y[k]<128?-e:e);
                    total+=e;peak=fmax(e,peak);
                }
                if(total>0) assert(fabs(raw/(total+.125*peak)-input.x[7*j])<1e-6);
            }
        }
        loop_feed(m,y,1);field_store(mem,&a,y);daughter_prime(dm,&y,1);
        written_prime(w,wm,&y,1);corpus_prime(&c,&cs,&y,1);
    }
    printf("768 greedy/exhaustive pairs, %.2f nodes, max fused-vs-separate error %.3g, paths and corrupt model passed\n",
           visited/768.,maxerr);
    free(db);free(dup);free(model);free(d);free(dm);free(w);free(wm);free(mem);
}
int main(int argc,char **argv) {
    if(argc!=2) return 1;
    LMemory *m=malloc(sizeof *m);assert(m);
    LProgram p;loop_compile(&p);cells(&p);rename_test(&p,m);phases();fused(&p,m,argv[1]);free(m);
}

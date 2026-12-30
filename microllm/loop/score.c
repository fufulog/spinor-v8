#include "../daughter/replay.h"
#include "mix.h"
typedef struct {
    double base,pred,early,bound,word;size_t n,nb,nw;
} LResult;
static unsigned arg(const char *s,unsigned limit) {
    char *end;unsigned long r=strtoul(s,&end,0);
    if(!*s || *end || r>limit) die("bad integer");
    return (unsigned)r;
}
static float rate(const char *s) {
    char *end;float r=strtof(s,&end);
    if(!*s || *end || !isfinite(r)||r<0||r>1.f) die("bad rate");
    return r;
}
static LResult one(LReadout *w,const PathRow *rows,const LQuery *q,const PQuery *field,const uint8_t *data,const Doc *doc,float lr,PathRow *dump) {
    LResult r={0};
    for(size_t j=doc->first;j<doc->first+doc->count;j++) {
        size_t target=rows[j].window_start+SEQ-SCORED+1;
        if(dump) {
            dump[j].file_start=rows[j].file_start;
            dump[j].window_start=rows[j].window_start;
        }
        for(unsigned k=0;k<SCORED;k++) {
            const LQuery *h=q+j*SCORED+k;
            LScore s=loop_path(w,h,field?field+j*SCORED+k:NULL,rows[j].logit[k],data[target+k],lr,
                               dump?dump[j].logit[k]:NULL);
            r.n++;r.base+=s.before;r.pred+=s.after;
            if(j==doc->first) r.early+=s.after-s.before;
            if(h->h[10].n){r.nb++;r.bound+=s.after-s.before;}
            if(h->mode){r.nw++;r.word+=s.after-s.before;}
        }
    }
    if(!isfinite(r.base+r.pred)) die("invalid loss");
    return r;
}
int main(int argc,char **argv) {
    if((argc!=12 && argc!=14) || (strcmp(argv[1],"m3")&&strcmp(argv[1],"v5")) ||
       (strcmp(argv[2],"train")&&strcmp(argv[2],"val")&&strcmp(argv[2],"test")) ||
       (strcmp(argv[3],"42")&&strcmp(argv[3],"43")&&strcmp(argv[3],"44")))
        die("usage: score PARENT SPLIT SEED STEPS MASK RATE EPOCHS FIXED MODEL|- CSV ROUNDS [TRAIN_STEPS TRAIN_ROUNDS]");
    const char *output=getenv("LOOP_PATH_OUT");
    int training=!strcmp(argv[2],"train"),fit=training && !output;
    unsigned steps=arg(argv[4],L_BOUND),mask=arg(argv[5],L_ALL),epochs=arg(argv[7],8),rounds=arg(argv[11],8);
    unsigned trained=argc==14?arg(argv[12],L_BOUND):steps,trained_rounds=argc==14?arg(argv[13],8):rounds;
    float lr=rate(argv[6]),fixed=rate(argv[8]);
    if((fit && (!epochs||!lr||fixed||!strcmp(argv[9],"-")||argc==14)) || (!fit && epochs) || (lr && fixed) ||
       (fixed && mask>L_COMPLETE) || (rounds && !(mask&L_PHASE)) || (argc==14 && !strcmp(argv[9],"-")))
        die("invalid schedule");
    char path[256];
    snprintf(path,sizeof path,"data/blood_%s.bin",argv[2]);Bytes data=read_bytes(path);
    snprintf(path,sizeof path,"runs/loop/cache/%s.%s.%s.bin",argv[1],argv[2],argv[3]);Bytes prior=read_bytes(path);
    snprintf(path,sizeof path,"runs/loop/cache/query.%s.%u.bin",argv[2],steps);Bytes inputs=read_bytes(path);
    size_t total=prior.size/sizeof(PathRow)*SCORED;
    if(inputs.size!=total*sizeof(LQuery)) die("misaligned loop cache");
    Bytes extra={0};
    if(mask>L_COMPLETE) {
        snprintf(path,sizeof path,"runs/loop/cache/field.%s.%s.bin",argv[1],argv[2]);extra=read_bytes(path);
        if(extra.size!=total*sizeof(PQuery)) die("misaligned spinor cache");
    }
    const PQuery *field=(const PQuery*)extra.data;
    const LQuery *q=(const LQuery*)inputs.data;
    const PathRow *rows=(const PathRow*)prior.data;
    Doc *docs;size_t count=schedule_files(data,prior,training,&docs);
    PathRow *dump=output?alloc(1,prior.size):NULL;
    LReadout *net=alloc(1,sizeof *net);
    LResult *result=alloc(count,sizeof *result);
    double t=omp_get_wtime();
    loop_init(net,mask,steps,rounds,fixed);
    if(fit) {
        double *sum=alloc(L_CONTEXTS*L_WIDTH,sizeof(*sum));
        for(unsigned pass=0;pass<epochs;pass++)
            for(size_t i=0;i<count;i++) {
                result[i]=one(net,rows,q,field,data.data,docs+i,lr,NULL);
                if(pass+1==epochs) for(unsigned j=0;j<L_CONTEXTS;j++) for(unsigned k=0;k<L_WIDTH;k++)
                    sum[j*L_WIDTH+k]+=net->w[j][k];
            }
        for(unsigned j=0;j<L_CONTEXTS;j++) for(unsigned k=0;k<L_WIDTH;k++)
            net->w[j][k]=(float)(sum[j*L_WIDTH+k]/count);
        if(loop_save(net,argv[9])) die("checkpoint save failed");
        free(sum);
    } else {
        if(strcmp(argv[9],"-") && (loop_load(net,argv[9])||net->mask!=mask||net->steps!=trained||
                                   net->rounds!=trained_rounds||net->fixed!=fixed))
            die("checkpoint mismatch");
        net->steps=steps;net->rounds=rounds;
        #pragma omp parallel
        {
            LReadout *w=alloc(1,sizeof *w);
            #pragma omp for schedule(dynamic,1)
            for(size_t i=0;i<count;i++) {
                *w=*net;
                result[i]=one(w,rows,q,field,data.data,docs+i,lr,dump);
            }
            free(w);
        }
    }
    FILE *f=fopen(argv[10],"wx");if(!f) die("new CSV needed");
    fprintf(f,"file_start,n,base_bits,loop_bits,early_delta,transfer_n,transfer_delta,word_n,word_delta\n");
    size_t wins=0;double a=0,b=0;
    for(size_t i=0;i<count;i++) {
        LResult r=result[i];wins+=r.pred<r.base;
        fprintf(f,"%zu,%zu,%.10f,%.10f,%.10f,%zu,%.10f,%zu,%.10f\n",docs[i].start,r.n,r.base*invln2,
                r.pred*invln2,r.early*invln2,r.nb,r.bound*invln2,r.nw,r.word*invln2);
        a+=r.base;b+=r.pred;
    }
    if(fclose(f)) die("write failed");
    fprintf(stderr,"%s %s %s d%u m%u r%u lr%.5g f%.3g ep%u %.8f -> %.8f (%+.8f) %zu/%zu %.2fs\n",
        argv[1],argv[2],argv[3],steps,mask,rounds,lr,fixed,epochs,a*invln2/total,b*invln2/total,
        (b-a)*invln2/total,wins,count,omp_get_wtime()-t);
    if(output) {
        FILE *p=fopen(output,"wbx");
        if(!p || fwrite(dump,1,prior.size,p)!=prior.size || fclose(p)) die("cannot save paths");
        free(dump);
    }
    free(net);free(result);free(docs);
    if(extra.data) munmap((void*)extra.data,extra.size);
    munmap((void*)data.data,data.size);munmap((void*)prior.data,prior.size);munmap((void*)inputs.data,inputs.size);
    return 0;
}

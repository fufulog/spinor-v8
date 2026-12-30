#include "engine.h"
static void known9(Binding9 *b,const char *id,int size,int pack,const char *design,int persist){
    char key[380],fm[256],rt[440];paths9(key,sizeof key,id,pack,design,size);
    snprintf(fm,sizeof fm,"runs/v9/model/%d.fm",size);
    snprintf(rt,sizeof rt,"%s.rates",key);
    bind9(b,id,pack,design,fm,rt,persist);
    assert(size==(int)b->bank.rows);
}
static void score_engine9(const Binding9 *b,const char *design,const char *split,int persist){
    char key[380],path[540];
    paths9(key,sizeof key,b->parent.id,b->pack,design,b->bank.rows);
    snprintf(path,sizeof path,"%s.%s.csv",key,split);
    Spans9 d=data9(split);double *ref=calloc((size_t)3*d.n,sizeof(double));assert(ref);
    FILE *f=fopen(path,"r");char buf[500];assert(f&&fgets(buf,sizeof buf,f));
    for(int i=0;i<d.n;i++){
        int j;double a,u,v,g;
        assert(fgets(buf,sizeof buf,f)&&sscanf(buf,"%d,%lf,%lf,%lf,%lf",&j,&a,&u,&v,&g)==5&&i==j);
        ref[3*i]=a;ref[3*i+1]=persist?v:u;ref[3*i+2]=g;
    }
    assert(fgetc(f)==EOF && !fclose(f));
    double err=0,mass=0,score=0,base=0,plain=0;
    #pragma omp parallel reduction(max:err,mass) reduction(+:score,base,plain)
    {
        Stream9 s;stream_init9(&s,b);Frame9 frame;
        #pragma omp for schedule(dynamic,4)
        for(int j=0;j<d.n;j++){
            stream_reset9(&s);double row[3]={0};
            const uint8_t *x=d.x+(size_t)j*129;
            for(int t=0;t<FM_D;t++){
                forecast9(b,&s,&frame,x[t]);
                double total=0,orig=0;for(int k=0;k<256;k++){
                    total+=frame.q[k];orig+=frame.cursor.q[k];
                }
                mass=fmax(mass,fmax(fabs(total-1),fabs(orig-1)));
                int y=x[t+1];
                row[0]-=log2(frame.p[y])/FM_D;row[1]-=log2(frame.cursor.q[y])/FM_D;
                row[2]-=log2(frame.q[y])/FM_D;
                accept9(&s,&frame,y);
            }
            for(int k=0;k<(persist?3:2);k++)err=fmax(err,fabs(row[k]-ref[3*j+k]));
            base+=row[0];plain+=row[1];score+=row[2];
        }
        stream_close9(&s);
    }
    printf("stream %s %s persist=%d n=%d base=%.9f raw=%.9f guard=%.9f discrepancy=%.5g mass=%.5g\n",
             key,split,persist,d.n*FM_D,base/d.n,plain/d.n,score/d.n,err,mass);
    assert(err<1e-8 && mass<1e-12);free(ref);free(d.raw);
}
static int continue9(const Binding9 *b,int cat,int count,uint64_t seed){
    Stream9 s;stream_init9(&s,b);stream_reset9(&s);
    int x=fgetc(stdin),status=0;Frame9 o;Rng rng={seed};
    if(x==EOF){fputs("prefix required\n",stderr);status=2;goto end;}
    for(int y;(y=fgetc(stdin))!=EOF;x=y){
        if(s.e.s->pos+(uint64_t)count>=16777216ULL){status=2;goto end;}
        forecast9(b,&s,&o,x);accept9(&s,&o,y);
    }
    if(ferror(stdin)){status=1;goto end;}
    for(int k=0;k<count;k++){
        forecast9(b,&s,&o,x);
        x=pick9(o.q,cat,&rng);
        accept9(&s,&o,x);
        if(fputc(x,stdout)==EOF){status=1;goto end;}
    }
    if(fflush(stdout))status=1;
end:
    stream_close9(&s);return status;
}
static double loop9(const Binding9 *b,Stream9 *s,const uint8_t *prefix,uint8_t *bytes,
                    int n,int with,int cat,uint64_t seed){
    Frame9 frame;stream_reset9(s);
    float z[256];
    for(int i=0;i<127;i++){
        if(with){forecast9(b,s,&frame,prefix[i]);accept9(s,&frame,prefix[i+1]);}
        else step9(&s->e,b->parent.mean,prefix[i],z);
    }
    uint8_t x=prefix[127];Rng rng={seed};
    double t=omp_get_wtime();
    for(int k=0;k<n;k++){
        if(with){
            forecast9(b,s,&frame,x);x=pick9(frame.q,cat,&rng);accept9(s,&frame,x);
        }else{
            step9(&s->e,b->parent.mean,x,z);
            if(cat){distribution(z,0,frame.p);x=pick9(frame.p,1,&rng);}
            else x=choose8(z);
        }
        bytes[k]=x;
    }
    return omp_get_wtime()-t;
}
static void timings9(const Binding9 *b,int n,int rounds){
    Spans9 d=data9("val");Stream9 s;stream_init9(&s,b);
    uint8_t *bytes=malloc(n>512?n:512);assert(bytes);
    // Resident counts include explicit weights, indexes and arrays, excluding
    // allocator overhead, orchestration metadata and per-call stack frames.
    size_t raw=b->base.ckpt_bytes+(b->pack?psize(b->base.c->buckets):0);
    size_t active=sizeof(VCore)+sizeof(Spin4Core)+b->base.core.model.np*4+
                       (b->pack?psize(b->base.c->buckets):0);
    puts("case,mode,round,n,seconds,bps,distinct,longest_run,hash,storage,resident,state,scratch");
    for(int r=0;r<rounds;r++)for(int j=0;j<4;j++){
        int which=(r+j)%4,cat=which>>1,with=which&1;
        const uint8_t *x=d.x+((r*97+37)%d.n)*129;
        loop9(b,&s,x,bytes,512,with,cat,1337);
        double sec=loop9(b,&s,x,bytes,n,with,cat,1337+r);
        int seen[256]={0},distinct=0,run=0,peak=0;
        for(int i=0;i<n;i++){
            distinct+=!seen[bytes[i]];seen[bytes[i]]=1;
            run=i&&bytes[i]==bytes[i-1]?run+1:1;
            if(run>peak)peak=run;
        }
        printf("%s,%s,%d,%d,%.9f,%.3f,%d,%d,%016llx,%zu,%zu,%zu,%zu\n",
                with?"memory":"parent",cat?"categorical":"greedy",r,n,sec,n/sec,distinct,peak,
                (unsigned long long)fm9_fingerprint(bytes,n),raw+with*(sizeof(Param9)+b->bank.bytes),
                active+with*(sizeof(Param9)+b->bank.ram+hot_bytes9(b->hot)),state_bytes(&s.e)+with*(sizeof(Intervals9)+sizeof(Depth9)+sizeof(Lags9)),
                with?sizeof(Frame9):cat?256*sizeof(double):0UL);
    }
    stream_close9(&s);free(d.raw);free(bytes);
}
static int packed9(const char *s){if(!strcmp(s,"pack"))return 1;if(!strcmp(s,"bare"))return 0;exit(2);}
int main(int argc,char **argv){
    Binding9 b;
    if(argc>=7 && !strcmp(argv[1],"check")){
        const char *split=argv[2],*design=argv[3];
        int size=atoi(argv[4]),pack=packed9(argv[5]);
        for(int i=6;i<argc;i++)for(int k=0;k<=1;k++){
            known9(&b,argv[i],size,pack,design,k);score_engine9(&b,design,split,k);
            release_binding9(&b);
        }
        return 0;
    }
    if(argc==8&&!strcmp(argv[1],"bench")){
        known9(&b,argv[5],atoi(argv[3]),packed9(argv[4]),argv[2],1);
        timings9(&b,parse_n9(argv[6],16000000),parse_n9(argv[7],1000));
        release_binding9(&b);return 0;
    }
    if(argc==6&&!strcmp(argv[1],"pack")){
        known9(&b,argv[5],atoi(argv[3]),packed9(argv[4]),argv[2],1);
        char path[340];
        snprintf(path,sizeof path,"runs/v9/model/%s_%d_%s_%s.ctl",argv[2],b.bank.rows,argv[4],b.parent.id);
        FILE *f=fopen(path,"wbx");
        if(!f){
            Param9 check;load_control9(&check,path,1);assert(!memcmp(&check,&b.control,sizeof check));
        }else assert(fwrite(&b.control,sizeof(Param9),1,f)==1&&!fclose(f));
        printf("%s %zu bytes (paired with %u-row archive)\n",path,sizeof(Param9),b.bank.rows);
        release_binding9(&b);return 0;
    }
    if((argc==9||argc==10)&&!strcmp(argv[1],"sample")){
        bind9(&b,argv[2],packed9(argv[3]),argv[4],argv[5],argv[6],1);
        if(strcmp(argv[7],"cat")&&strcmp(argv[7],"greedy"))return 2;
        int n=parse_n9(argv[8],16000000);
        int rc=continue9(&b,!strcmp(argv[7],"cat"),n,argc>9?(uint64_t)parse_n9(argv[9],2147483647):1337);
        release_binding9(&b);return rc;
    }
    fputs("stream check SPLIT DESIGN ROWS bare|pack ID ...\n"
          "stream bench DESIGN ROWS bare|pack ID N REPS\n"
          "stream pack DESIGN ROWS bare|pack ID\n"
          "stream sample ID bare|pack DESIGN ARCHIVE.fm FILE.ctl cat|greedy N [SEED] <prefix >continuation\n",stderr);
    return 2;
}

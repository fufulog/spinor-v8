// An explicit, caller-selected memory. This test uses a single-byte field
// so that the logits presented to every specialist are exactly identical.
static size_t prompt_key(char *buf,size_t size,unsigned key) {
    int n=snprintf(buf,size,"const PROJECT_MODE_%04u: u8 = ",key);
    if(n<=0 || (size_t)n>=size) fail_live("fixture overflow");
    return (size_t)n;
}
static int fact_value(unsigned key,unsigned arm) {
    return '0'+(int)((key*7+key/5+arm*3+2)%10);
}
static void swap_trial(Runner *r,const char *dir) {
    puts("copies,id,truth_a,truth_b,base,answer_a,answer_b,restored,hit,prob_a,prob_b");
    for(unsigned c=1;c<=16;c*=16) {
        Corpus mem[2];Bytes store[2];
        for(unsigned a=0;a<2;a++) {
            char path[4096],buf[65536];size_t pos=0;
            for(unsigned j=0;j<c;j++) for(unsigned id=0;id<64;id++) {
                pos+=prompt_key(buf+pos,sizeof buf-pos,id);
                buf[pos++]=(char)fact_value(id,a);
                buf[pos++]='\n';buf[pos++]=0;
            }
            if(snprintf(path,sizeof path,"%s/swap.%u.%u",dir,c,a)>=(int)sizeof path ||
               corpus_build(path,(uint8_t*)buf,pos,0)) fail_live("cannot compile fixture");
            store[a]=read_bytes(path);
            if(corpus_view(mem+a,store[a].data,store[a].size)) fail_live("broken fixture");
        }
        for(unsigned id=0;id<80;id++) {
            char prompt[128];size_t n=prompt_key(prompt,sizeof prompt,id);
            setup(r,(uint8_t*)prompt,0,n);
            LQuery q;PQuery pq;
            loop_query(&r->p,&r->tape,r->loop.steps,&q);
            field_query(&r->memory,&r->start,&pq);
            Decoder d={&r->l->net,&r->l->context,&r->prior.w,&r->base,&r->prior.corpus,&r->cs,&r->loop,&q,&pq};
            double p[4][256];Best best[4];
            best[0]=decode(&d,r->l->last,NULL,0,1,p[0]);
            int hit=0;
            for(int j=1;j<=3;j++) {
                const Corpus *expert=mem+((j-1)%2);
                CState cs;corpus_reset(expert,&cs);
                corpus_prime(expert,&cs,(uint8_t*)prompt,n);
                int found=cs.range[cs.size-1].len==n;
                hit+=found;
                Decoder v=d;
                if(found) {v.corpus=expert;v.cs=&cs;}
                best[j]=decode(&v,r->l->last,NULL,0,1,p[j]);
                if(!found && memcmp(p[0],p[j],sizeof p[0])) fail_live("miss changed base");
            }
            if(hit!=(id<64?3:0) || memcmp(p[1],p[3],sizeof p[1])) fail_live("unstable memory switch");
            int a=fact_value(id,0),b=fact_value(id,1);
            printf("%u,%u,%d,%d,%u,%u,%u,%u,%d,%.12g,%.12g\n",c,id,a,b,best[0].byte,best[1].byte,
                   best[2].byte,best[3].byte,hit!=0,p[1][a],p[2][b]);
        }
        for(unsigned i=0;i<2;i++) munmap((void*)store[i].data,store[i].size);
    }
}

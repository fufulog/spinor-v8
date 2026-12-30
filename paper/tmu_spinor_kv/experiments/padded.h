/* Partition the recovered four-case aggregate into disjoint scored targets. */
static void padded(int arms[],int na) {
    ByteData pi_data=data_open("live_jobs.bin"), packed=data_open("four_padded.bin");
    PrimIndex pi=prim_index_build(&pi_data); assert(pi.n_eps==18 && packed.len==32772);
    const int ix[4]={0,1,6,12};
    puts("job,arm,step,prompt_n,prompt_bits,prompt_hits,ref_n,ref_bits,ref_hits,pad_n,pad_bits,pad_hits");
    for(int j=0;j<4;j++){
        PrimEp ep=pi.eps[ix[j]];
        const uint8_t *x=packed.data+8193*j;
        assert(ep.len<8193 && !memcmp(x,pi_data.data+ep.off,ep.len));
        for(size_t b=ep.len;b<8193;b++)assert(x[b]=='\n');
        for(int a=0;a<na;a++){
            int arm=arms[a];start_case(arm);
            double sums[3]={0}; int hits[3]={0},counts[3]={0};
            for(int p=0;p<T8;p+=step){
                feed(x,p,step);
                for(int k=0;k<step;k++){
                    size_t idx=p+k+1;
                    int part=idx<ep.split?0:(idx<ep.len?1:2),am;
                    double loss=bpb_clean(logits+k*256,x[idx],&am);
                    if(live)mask[(idx-1)/4]|=loss>.5;
                    sums[part]+=loss;hits[part]+=am==x[idx];counts[part]++;
                }
                push_mask(p,step);
            }
            printf("%d,%d,%d",12+ix[j],arm,step);
            for(int t=0;t<3;t++)printf(",%d,%.10f,%d",counts[t],sums[t],hits[t]);
            putchar('\n');
        }
    }
    free(pi.eps);data_close(&pi_data);data_close(&packed);
}

        /* Negative-control outputs use the original unsplit kernel of each format.
           Timed passes overwrite one common output and include final reduction. */
        CUdeviceptr parts,answer;
        CHECK_CU(C.cuMemAlloc(&parts,8*128*68*4));
        CHECK_CU(C.cuMemAlloc(&answer,sizeof h_q));
        CUfunction merge;
        CHECK_CU(C.cuModuleGetFunction(&merge,mod,"finish_parts"));
        const char *names[]={"attn_fp16","fp_unroll","attn_bc5_tmu","attn_bc5_sw",
                             "split_fp16","vector_fp16","split_tmu","split_sw"};
        int formats[]={0,0,1,2,0,0,1,2};
        CUfunction fn[8];
        for(int k=0;k<8;k++) CHECK_CU(C.cuModuleGetFunction(fn+k,mod,names[k]));
        CUdeviceptr kp[]={d_k,texK,d_kbc5},vp[]={d_v,texV,d_vbc5};
        float reference[3][512];
        for(int k=0;k<3;k++){
            void *pa[]={&d_q,&kp[k],&vp[k],&d_beta,&answer,&Td,&Dd};
            CHECK_CU(C.cuLaunchKernel(fn[k?k+1:0],H,1,1,256,1,1,0,NULL,pa,NULL));
            CHECK_CU(C.cuMemcpyDtoH(reference[k],answer,sizeof h_q));
        }
        double max_err=0;
        for(int i=0;i<512;i++)max_err=fmax(max_err,fabs(reference[1][i]-reference[2][i]));
        fprintf(stderr,"T=%d orig_SW_vs_TMU_max=%.9g\n",T,max_err);
        int kind[40],ns[40],idx[40],count=0;
        for(int k=0;k<8;k++) {
            for(int S=k<4?1:4;S<=(k<4?1:128);S*=2){
                kind[count]=k; ns[count]=S; idx[count]=count; count++;
            }
        }
        uint32_t order_rng=36710+T;
        for(int rep=-1;rep<11;rep++){
            for(int j=count-1;j>0;j--){
                order_rng=order_rng*1664525u+1013904223u;
                int r=(int)(((uint64_t)order_rng*(j+1))>>32);
                int tmp=idx[r]; idx[r]=idx[j]; idx[j]=tmp;
            }
            for(int j=0;j<count;j++){
                int k=kind[idx[j]],S=ns[idx[j]],fmt=formats[k];
                int iters=rep<0?2:(T==8192?25:(T==32768?9:6));
                if(k<4 && T>=32768) iters=3;
                void *pa[]={&d_q,&kp[fmt],&vp[fmt],&d_beta,S>1?&parts:&answer,&Td,&Dd};
                void *ma[]={&parts,&answer,&S};
                for(int it=-1;it<iters;it++){
                    if(it==0) CHECK_CU(C.cuEventRecord(ev0,NULL));
                    CHECK_CU(C.cuLaunchKernel(fn[k],H,S,1,256,1,1,0,NULL,pa,NULL));
                    if(S>1) CHECK_CU(C.cuLaunchKernel(merge,H,1,1,256,1,1,0,NULL,ma,NULL));
                }
                CHECK_CU(C.cuEventRecord(ev1,NULL));
                CHECK_CU(C.cuEventSynchronize(ev1));
                float ms;
                CHECK_CU(C.cuEventElapsedTime(&ms,ev0,ev1));
                float out[512];
                CHECK_CU(C.cuMemcpyDtoH(out,answer,sizeof out));
                double err=0,ref=0,ownerr=0,ownref=0,absmax=0;
                for(int i=0;i<512;i++){
                    assert(isfinite(out[i]));
                    double a=reference[0][i],b=reference[fmt][i];
                    err+=(out[i]-a)*(out[i]-a); ref+=a*a;
                    ownerr+=(out[i]-b)*(out[i]-b); ownref+=b*b;
                    absmax=fmax(absmax,fabs(out[i]-b));
                }
                assert(sqrt(ownerr/ownref)<.001);
                if(rep>=0) printf("%d,%d,%d,%s,%d,%d,%.6f,%.9g,%.9g,%.9g\n",T,rep,j,names[k],S,iters,1e3*ms/iters,sqrt(err/ref),sqrt(ownerr/ownref),absmax);
            }
        }
        assert(fflush(stdout)==0);
        CHECK_CU(C.cuMemFree(parts)); CHECK_CU(C.cuMemFree(answer));

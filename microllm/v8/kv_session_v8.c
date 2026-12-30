// One process owns one append-only V8 session. Commands are framed by byte
// count to preserve arbitrary input, including NUL. See kv_session.py.
#define _DEFAULT_SOURCE
#define V8_SESSION 1
#include "v8_shared.h"
#include "v8_engine.h"

#ifdef V8_KV_FP16
#define SESSION_FILE "runs/v8/build/session_fp16"
#define KV_KIND "fp16"
#define KV_SIZE 4
#else
#define SESSION_FILE "runs/v8/build/session"
#define KV_KIND "bc5"
#define KV_SIZE 1
#endif

static size_t free_memory(void) {
    CUresult (*get_info)(size_t *,size_t *) = sym_req(G.h_cuda,"cuMemGetInfo_v2");
    size_t avail,total;
    CU_CHK(get_info(&avail,&total));
    return avail;
}

static int best_byte(const float *z) {
    int best=0;
    for(int i=0;i<256;i++) {
        if(!isfinite(z[i])) { fprintf(stderr,"non-finite logits\n"); exit(1); }
        if(z[i]>z[best]) best=i;
    }
    return best;
}

static void set_focus(VEngine *e,VFocus f) {
    CU_CHK(G.cuMemcpyHtoD(e->tmu_dev+offsetof(VTMUDev,focus),&f,sizeof f));
}

static void append(VEngine *e,const unsigned char *bytes,int n,float *z) {
    // Request only the final row. Never retokenize or replay the prefix.
    int x[VT];
    for(int i=0;i<n;i+=VT) {
        int t=n-i<VT?n-i:VT;
        for(int j=0;j<t;j++) x[j]=bytes[i+j];
        vrun(e,x,t,NULL,NULL);
        if(i+t==n) vout(e,z,VB(e,logits)+(t-1)*256*sizeof(float),256*sizeof(float));
    }
}

int main(int argc,char **argv) {
    int cap=262144;
    if(argc==3) {
        char *end;
        long n=strtol(argv[2],&end,10);
        if(*end || n<2048 || n>262144 || (n&(n-1))) {
            fprintf(stderr,"expected a power of two from 2048 through 262144\n");
            return 2;
        }
        cap=(int)n;
    } else if(argc!=2) {
        fprintf(stderr,"usage: %s CHECKPOINT [CAPACITY]\n",argv[0]);
        return 2;
    }
    init_driver();
    Model m; from_ckpt(&m,argv[1]);
    g_v8_cu_override=SESSION_FILE ".cu";
    g_v8_ptx_override=SESSION_FILE ".ptx";
    VEngine e; vinit(&e,&m);
    model_free(&m);
    CUdeviceptr snap=gpu_alloc(sizeof(VState));
    size_t row_size=e.nl*(4*VD+VH)*sizeof(float);
    CUdeviceptr row=gpu_alloc(row_size);
    size_t avail=free_memory();
    size_t storage=(size_t)e.nl*(2*VD*KV_SIZE+VH*sizeof(float))*cap;
    if(storage+64*1024*1024>avail) {
        fprintf(stderr,"Need %zu MiB of cold KV plus workspace, only %zu MiB free\n",storage>>20,avail>>20);
        return 2;
    }
    vtmu_enable(&e,cap,cap);
    vreset(&e,1);
    float z[256]={0},saved[256]={0};
    int mark=-1;
    VTMUDev controls;
    CU_CHK(G.cuMemcpyDtoH(&controls,e.tmu_dev,sizeof controls));
    const VTMUDev defaults=controls;
    unsigned char *buf=malloc(cap);
    if(!buf) return 1;
    setvbuf(stdout,NULL,_IOLBF,0);
    printf("{\"format\":\"%s\",\"capacity\":%d,\"layers\":%d,\"cold_bytes\":%zu,"
           "\"hot_bytes\":%zu,\"free_bytes\":%zu}\n",KV_KIND,cap,e.nl,avail-free_memory(),sizeof(VState),free_memory());
    char line[128];
    while(fgets(line,sizeof line,stdin)) {
        char op[16],extra;
        int n=-1;
        int fields=sscanf(line,"%15s %d %c",op,&n,&extra);
        if(fields==3 && !strcmp(op,"focus")) {
            VFocus f={.anchor=e.tmu_pos};
            if(sscanf(line,"%*s %d %d %f %c",&f.begin,&f.end,&f.bias,&extra)!=3 ||
               f.begin<0 || f.end<=f.begin || f.end>e.tmu_pos-VW ||
               !isfinite(f.bias) || fabsf(f.bias)>32) {
                puts("{\"error\":\"expected a non-empty cold KV interval and finite bias in [-32,32]\"}");
                continue;
            }
            set_focus(&e,f);
            printf("{\"pos\":%d}\n",e.tmu_pos);
            continue;
        }
        if(fields<1 || fields>2 || !strchr(line,'\n')) return 2;
        double start=now_sec();
        int length=0;
        if(!strcmp(op,"append") || !strcmp(op,"generate")) {
            if(n<=0 || n>cap) return 2;
            int input=op[0]=='a';
            if(input && fread(buf,1,n,stdin)!=(size_t)n) return 2;
            if(n>cap-e.tmu_pos || (!input && !e.tmu_pos)) {
                printf("{\"error\":\"capacity or empty context\",\"pos\":%d}\n",e.tmu_pos);
                continue;
            }
            if(input) append(&e,buf,n,z);
            else for(int i=0;i<n;i++){
                int byte=best_byte(z);
                buf[length++]=(unsigned char)byte;
                vrun(&e,&byte,1,z,NULL);
            }
        } else if(!strcmp(op,"reset")) {
            vreset(&e,1);
            CU_CHK(G.cuMemcpyHtoD(e.tmu_dev,&defaults,sizeof defaults));
            mark=-1;
        } else if(!strcmp(op,"mark")) {
            // Commit complete quads, including any prefix pending in the hot
            // ring. The partial quad is repacked from the saved hot ring.
            vtmu_commit(&e,e.tmu_pos);
            CU_CHK(FC.cuStreamSynchronize(e.stream));
            CU_CHK(G.cuMemcpyDtoD(snap,e.s,sizeof(VState)));
            CU_CHK(G.cuMemcpyDtoH(&controls,e.tmu_dev,sizeof controls));
            memcpy(saved,z,sizeof z);
            mark=e.tmu_pos;
        } else if(!strcmp(op,"back") && mark>=0) {
            CU_CHK(G.cuMemcpyDtoD(e.s,snap,sizeof(VState)));
            CU_CHK(G.cuMemcpyHtoD(e.tmu_dev,&controls,sizeof controls));
            vtmu_sync_pos(&e,mark);
            memcpy(z,saved,sizeof z);
        } else if(!strcmp(op,"unfocus")) {
            set_focus(&e,(VFocus){0});
        } else if(!strcmp(op,"window") && n>=VW && n<=cap) {
            CU_CHK(G.cuMemcpyHtoD(e.tmu_dev+offsetof(VTMUDev,horizon),&n,sizeof n));
        } else if(!strcmp(op,"dense") && (n==0||n==1)) {
            vtmu_set_exact(&e,n);
        } else if(!strcmp(op,"read") && n>=0 && n<(e.tmu_pos&~3)) {
            vtmu_commit(&e,e.tmu_pos);
            void *args[]={&e.tmu_dev,&n,&row};
            launch_grid_s(gpu_fn(e.mod,"session_read"),e.nl,1,VD,args,e.stream);
            float data[VMAXL][4*VD+VH];
            vout(&e,data,row,row_size);
            printf("{\"bytes\":%zu}\n",row_size);
            if(fwrite(data,1,row_size,stdout)!=row_size) return 1;
            if(fflush(stdout)!=0) return 1;
            continue;
        } else if(!strcmp(op,"logits") && e.tmu_pos) {
            fputc('[',stdout);
            for(int i=0;i<256;i++) printf("%s%.9g",i?",":"",z[i]);
            puts("]");
            continue;
        } else if(!strcmp(op,"quit")) break;
        else { puts("{\"error\":\"invalid command or position\"}"); continue; }
        int pos;
        vout(&e,&pos,VS_PTR(&e,pos),sizeof pos);
        if(pos!=e.tmu_pos) {fprintf(stderr,"host/device position mismatch\n"); return 1;}
        double dt=now_sec()-start;
        printf("{\"pos\":%d,\"next\":%d,\"ms\":%.4f,\"hex\":\"",pos,pos?best_byte(z):-1,dt*1000);
        for(int i=0;i<length;i++) printf("%02x",buf[i]);
        puts("\"}");
    }
    free(buf);
    vtmu_free(&e);
    return 0;
}

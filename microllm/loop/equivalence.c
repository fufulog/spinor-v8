#include "live_base.h"
#include "parallel.h"
static size_t total;
static void same_device(CUdeviceptr a,CUdeviceptr b,size_t n,int step,int layer,const char *item) {
    static float x[512*256],y[512*256];
    if(n>512*256) fail_live("size");
    CU_CHK(G.cuMemcpyDtoH(x,a,n*4));CU_CHK(G.cuMemcpyDtoH(y,b,n*4));
    for(size_t j=0;j<n;j++) if(!isfinite(x[j]) || memcmp(x+j,y+j,4)){
        fprintf(stderr,"mismatch chunk %d layer %d %s[%zu] %.9g %.9g\n",step,layer,item,j,x[j],y[j]);
        exit(1);
    }
    total+=n;
}
int main(void) {
    Live *l=calloc(1,sizeof *l);if(!l) return 1;
    start_live(l,"runs/daughter/models/m3.spinor.42.bin");init_local();
    ByteData data=data_open("data/blood_val.bin");
    static const int lengths[]={1,2,4,1,8,16,32,64,127,1,1,1,128,255,256,257,511,512,1,7,17,29,53,1};
    Workspace other;
    ModelCfg c=l->model.cfg;
    ws_init(&other,c,1,512,c.default_K);
    for(int i=0;i<3;i++){
        stream_state_reset(&l->prompt);stream_state_reset(&l->work);
        int pos=0;
        for(int z=0;z<24+64;z++) {
            int n=z<24?lengths[(z+i*7)%24]:1;
            int a[512];
            for(int j=0;j<n;j++) a[j]=i==0?data.data[pos+j]:i==1?(pos+j)*117%256:' ';
            model_stream_chunk(&l->model,&l->workspace,&l->prompt,a,n);
            parallel_chunk(&l->model,&other,&l->work,a,n);
            same_device(l->workspace.logits,other.logits,n*256,z,-1,"logits");
            if(l->work.pos!=l->prompt.pos) fail_live("position mismatch");
            for(int k=0;k<c.n_layers;k++) {
                StreamLayerState *p=&l->prompt.L[k],*q=&l->work.L[k];
                int h=c.n_heads;
#define SAME(x,len) same_device(p->x,q->x,len,z,k,#x)
                SAME(conv_r,8*c.dim);SAME(conv_i,8*c.dim);
                SAME(ortho_mr,h*32*32);SAME(ortho_mi,h*32*32);
                SAME(ema_rr,h*8*32);SAME(ema_ri,h*8*32);SAME(holo_state,h*128);
                SAME(loc_kr,h*256*32);SAME(loc_ki,h*256*32);
                SAME(loc_vr,h*256*32);SAME(loc_vi,h*256*32);
#undef SAME
            }
            pos+=n;
        }
        printf("stream %d: %d tokens, all logits and persistent state words identical\n",i,pos);
    }
    printf("bitwise comparisons %zu\n",total);
    ws_free(&other);data_close(&data);stop_live(l);
}

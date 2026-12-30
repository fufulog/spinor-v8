// Use the original kernel with the actual pre-chunk memory to isolate the
// first compartment from the other three additive mixers.
#include "live_base.h"
#include "head.h"
static void pull(float *p,CUdeviceptr x,size_t n) {CU_CHK(G.cuMemcpyDtoH(p,x,n*sizeof(float)));}
static void vectors(float dst[64][32][2],CUdeviceptr r,CUdeviceptr i,int h) {
    static float a[64*256],b[64*256];
    pull(a,r,64*256);pull(b,i,64*256);
    for(int j=0;j<64;j++) for(int d=0;d<32;d++) {
        int pos=j*256+h*32+d;
        dst[j][d][0]=a[pos];dst[j][d][1]=b[pos];
    }
}
int main(void) {
    Live *l=calloc(1,sizeof *l);if(!l) return 1;
    start_live(l,"runs/daughter/models/m3.spinor.42.bin");
    Model *m=&l->model;
    int heads=m->cfg.n_heads,T=64,rot=m->cfg.ortho_rot;
    if(heads!=8 || m->cfg.dim!=256 || m->cfg.n_layers!=8) return 1;
    ByteData data=data_open("data/blood_val.bin");
    int x[576];for(int i=0;i<576;i++) x[i]=data.data[i];
    stream_state_reset(&l->prompt);
    model_stream_chunk(m,&l->workspace,&l->prompt,x,512);
    stream_state_copy(&l->work,&l->prompt);
    model_stream_chunk(m,&l->workspace,&l->work,x+512,T);
    double ec=0,ey=0,egpu=0;
    for(int a=0;a<8;a++) {
        StepAct *s=l->workspace.S+a;
        StreamLayerState *state=l->prompt.L+a;
        CUdeviceptr qr=m->cfg.use_geo?s->psi_r:s->qnr,qi=m->cfg.use_geo?s->psi_i:s->qni;
        float gr[512],rr[512],ri[512],ar[8192],ai[8192];
        pull(gr,s->ctrl,512);pull(rr,m->sl2c_Rr[a],512);pull(ri,m->sl2c_Ri[a],512);
        pull(ar,state->ortho_mr,8192);pull(ai,state->ortho_mi,8192);
        void *args[]={&qr,&qi,&s->knr,&s->kni,&s->vnr,&s->vni,&m->sl2c_Rr[a],&m->sl2c_Ri[a],&s->ctrl,
                      &state->ortho_mr,&state->ortho_mi,&s->yr,&s->yi,&T,&heads,&rot};
        launch_grid(SK.loxo_ortho_r32_stream,1,heads,256,args);
        for(int h=0;h<heads;h++) {
            HeadExample e;
            vectors(e.keys,s->knr,s->kni,h);vectors(e.values,s->vnr,s->vni,h);
            vectors(e.queries,qr,qi,h);vectors(e.outputs,s->yr,s->yi,h);
            for(int i=0;i<T;i++) e.gate[i]=1.f/(1.f+expf(-gr[i*heads+h]));
            for(int i=0;i<32;i++) for(int j=0;j<32;j++) {
                int t=(h*32+i)*32+j;
                e.initial[i][j][0]=ar[t];e.initial[i][j][1]=ai[t];
            }
            for(int p=0;p<16;p++) for(int i=0;i<2;i++) for(int j=0;j<2;j++) {
                int t=(h*16+p)*4+i*2+j,active=rot==1 || (rot==2&&h>=4);
                e.rotor[p][i][j][0]=active?rr[t]:(i==j);
                e.rotor[p][i][j][1]=active?ri[t]:0;
            }
            check_head(&e,&ec,&ey,&egpu);
        }
    }
    printf("M3, 64 heads x 64 steps x 32 complex coordinates, max |delta c| %.9g, |delta y| %.9g, |delta vs GPU| %.9g\n",ec,ey,egpu);
    data_close(&data);stop_live(l);
    return fmax(fmax(ec,ey),egpu)>2e-5;
}

#ifdef ORIGINAL_LOCAL
#define parallel_chunk model_stream_chunk
static void init_local(void) {}
#else
// Local replacement in this executable only. Build the same upstream
// forward body with a single changed call site. Training stays untouched.
static CUfunction rotor,local_head,commit_recent;
static void init_local(void) {
    CUmodule m=gpu_compile_ptx_file("loop/local.cu","runs/loop/build/local.ptx");
    rotor=gpu_fn(m,"spin_rotate");local_head=gpu_fn(m,"spin_local");commit_recent=gpu_fn(m,"spin_commit");
}
static void parallel_local(void **a,int t,int h) {
    if(t>1) {
        void *r[]={a[0],a[1],a[2],a[3],a[6],a[16],a[17],a[18]};
        launch1d(rotor,t*h*32,256,r);
    }
    launch_grid(local_head,t,h,256,a);
    if(t>1) {
        void *r[]={a[2],a[3],a[4],a[5],a[10],a[11],a[12],a[13],a[16],a[17],a[18]};
        launch1d(commit_recent,(t<256?t:256)*h*32,256,r);
    }
}
#include "local_forward.h"
#endif

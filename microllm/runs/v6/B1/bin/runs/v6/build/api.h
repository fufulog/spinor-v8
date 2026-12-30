typedef void *CUgraph;
typedef void *CUgraphExec;
typedef void *CUevent;

enum { FAST_PREC_F32 = 0, FAST_PREC_F16 = 1, FAST_PREC_I8 = 2 };
enum { FAST_MAX_T = 64, FAST_LOC_SPLITS = 4, FAST_MAX_CKPTS = 16 };

typedef struct {
    CUresult (*cuStreamCreate)(CUstream *, unsigned int);
    CUresult (*cuStreamDestroy)(CUstream);
    CUresult (*cuStreamSynchronize)(CUstream);
    CUresult (*cuStreamBeginCapture)(CUstream, int);
    CUresult (*cuStreamEndCapture)(CUstream, CUgraph *);
    CUresult (*cuGraphInstantiateWithFlags)(CUgraphExec *, CUgraph, unsigned long long);
    CUresult (*cuGraphLaunch)(CUgraphExec, CUstream);
    CUresult (*cuGraphDestroy)(CUgraph);
    CUresult (*cuGraphExecDestroy)(CUgraphExec);
    CUresult (*cuEventCreate)(CUevent *, unsigned int);
    CUresult (*cuEventDestroy)(CUevent);
    CUresult (*cuEventRecord)(CUevent, CUstream);
    CUresult (*cuStreamWaitEvent)(CUstream, CUevent, unsigned int);
    CUresult (*cuMemcpyHtoDAsync)(CUdeviceptr, const void *, size_t, CUstream);
    CUresult (*cuMemcpyDtoHAsync)(void *, CUdeviceptr, size_t, CUstream);
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr, CUdeviceptr, size_t, CUstream);
    int loaded;
} FastCudaApi;

static FastCudaApi FC;

static void fast_cuda_api_init(void) {
    if (FC.loaded) return;
    FC.cuStreamCreate  = sym_req(G.h_cuda, "cuStreamCreate");
    FC.cuStreamDestroy = sym_req(G.h_cuda, "cuStreamDestroy_v2");
    FC.cuStreamSynchronize = sym_req(G.h_cuda, "cuStreamSynchronize");
    FC.cuStreamBeginCapture = sym_req(G.h_cuda, "cuStreamBeginCapture_v2");
    FC.cuStreamEndCapture = sym_req(G.h_cuda, "cuStreamEndCapture");
    FC.cuGraphInstantiateWithFlags = sym_req(G.h_cuda, "cuGraphInstantiateWithFlags");
    FC.cuGraphLaunch = sym_req(G.h_cuda, "cuGraphLaunch");
    FC.cuGraphDestroy = sym_req(G.h_cuda, "cuGraphDestroy");
    FC.cuGraphExecDestroy = sym_req(G.h_cuda, "cuGraphExecDestroy");
    FC.cuEventCreate = sym_req(G.h_cuda, "cuEventCreate");
    FC.cuEventDestroy = sym_req(G.h_cuda, "cuEventDestroy_v2");
    FC.cuEventRecord = sym_req(G.h_cuda, "cuEventRecord");
    FC.cuStreamWaitEvent = sym_req(G.h_cuda, "cuStreamWaitEvent");
    FC.cuMemcpyHtoDAsync = sym_req(G.h_cuda, "cuMemcpyHtoDAsync_v2");
    FC.cuMemcpyDtoHAsync = sym_req(G.h_cuda, "cuMemcpyDtoHAsync_v2");
    FC.cuMemcpyDtoDAsync = sym_req(G.h_cuda, "cuMemcpyDtoDAsync_v2");
    FC.loaded = 1;
}

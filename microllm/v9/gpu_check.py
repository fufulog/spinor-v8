"""Fail closed on an unhealthy CUDA runtime. Never touch display or power controls."""
import ctypes as C
from datetime import datetime, timezone
from pathlib import Path
import subprocess, sys

def cuda():
    lib = C.CDLL("libcuda.so.1")
    def call(fn, *args):
        ret=getattr(lib,fn)(*args)
        if ret:
            desc=C.c_char_p()
            lib.cuGetErrorName(ret,C.byref(desc))
            raise RuntimeError(f"{fn} returned {ret} ({desc.value!r})")
    v=C.c_int()
    call("cuDriverGetVersion",C.byref(v))
    print("driver library",v.value,flush=True)
    call("cuInit",0)
    call("cuDeviceGetCount",C.byref(v))
    print("devices",v.value,flush=True)
    if v.value==0:raise RuntimeError("no visible device")
    d=C.c_int()
    call("cuDeviceGet",C.byref(d),0)
    ctx=C.c_void_p()
    call("cuDevicePrimaryCtxRetain",C.byref(ctx),d)
    try:
        call("cuCtxSetCurrent",ctx)
        left,total=C.c_size_t(),C.c_size_t()
        call("cuMemGetInfo_v2",C.byref(left),C.byref(total))
        print("VRAM MiB free/total",left.value>>20,total.value>>20,flush=True)
        if left.value<128<<20: raise RuntimeError("insufficient smoke-test headroom")
        p=C.c_uint64()
        call("cuMemAlloc_v2",C.byref(p),C.c_size_t(4096))
        try:
            call("cuMemsetD32_v2",p,C.c_uint(0x3c003c00),C.c_size_t(1024))
            arr=(C.c_uint32*1024)()
            call("cuMemcpyDtoH_v2",arr,p,C.c_size_t(4096))
            call("cuCtxSynchronize")
            if any(q!=0x3c003c00 for q in arr):raise RuntimeError("device transfer mismatch")
        finally:
            call("cuMemFree_v2",p)
    finally:
        call("cuDevicePrimaryCtxRelease_v2",d)
    print("CUDA context, allocation and transfer passed")

def check():
    print(datetime.now(timezone.utc).isoformat(),flush=True)
    for f in sorted(Path("/sys/bus/pci/devices").glob("*/vendor")):
        if f.read_text().strip()!="0x10de":continue
        pci=f.parent
        if not (pci/"class").read_text().startswith("0x03"):continue
        print(pci.name, "runtime_status",(pci/"power/runtime_status").read_text().strip(),flush=True)
    try:
        rc=subprocess.run(["nvidia-smi","--query-gpu=name,pstate,memory.free,memory.total","--format=csv"],timeout=6)
        print("nvidia-smi status",rc.returncode,flush=True)
    except (OSError,subprocess.TimeoutExpired) as e:print(e,flush=True)
    return subprocess.run([sys.executable,__file__,"--driver"],timeout=15).returncode
if __name__=="__main__":
    try:
        if sys.argv[1:]==["--driver"]:cuda()
        else:raise SystemExit(check())
    except (RuntimeError,OSError,subprocess.TimeoutExpired) as e:
        print(e,flush=True)
        raise SystemExit(1)

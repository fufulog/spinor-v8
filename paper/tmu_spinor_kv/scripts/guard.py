#!/usr/bin/env python3
"""Run a short local CUDA control only in a free slot. Never signal another process."""
import os, subprocess as sp, sys, time
from pathlib import Path
here = Path(__file__).resolve().parents[1]
def tasks():
    # pgrep truncates names over 15 bytes. Read exact executable names as well.
    busy = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            if (p/'comm').read_text().strip() in {'engine_v8','kv_blood_gpu_v8','kv_blood_gpu_v8_8k'[:15]} or os.readlink(p/'exe').split('/')[-1] in {'kv_blood_gpu_v8_8k','engine_v8','kv_blood_gpu_v8'}:
                busy.append(p.name)
        except (OSError, PermissionError):
            pass
    return busy
def guarded(args):
    for task in ['engine_v8','kv_blood_gpu_v8']:
        if sp.run(['pgrep','-x',task]).returncode != 1:
            raise SystemExit('Busy parent. No launch.')
    q = sp.check_output(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu,temperature.gpu,driver_version','--format=csv,noheader,nounits'],text=True).splitlines()[0]
    print(time.strftime('%FT%TZ', time.gmtime()),'GPU before process (name, MiB, load %, temp C, driver)',q,'command',args,file=sys.stderr,flush=True)
    if int(q.split(',')[1]) >= 1000 or tasks():
        raise SystemExit('Busy GPU. No launch.')
    env = dict(os.environ, TMPDIR=str(here/'build'), CUDA_CACHE_PATH=str(here/'build/cache'), PYTHONDONTWRITEBYTECODE='1')
    start = time.monotonic()
    proc = sp.Popen(args,cwd=here/'build',env=env)
    try:
        while True:
            try:
                ret = proc.wait(timeout=1)
                print('Elapsed %.2fs'%(time.monotonic()-start), 'exit',ret,file=sys.stderr)
                return ret
            except sp.TimeoutExpired:
                if tasks() or time.monotonic()-start>165:
                    raise SystemExit('New parent job or 165s budget reached, stopping only this control')
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()
if __name__=='__main__':
    raise SystemExit(guarded(sys.argv[1:]))

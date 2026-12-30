#!/usr/bin/env python3
"""Short, sequential review controls. Each command rechecks device availability."""
import os,sys,subprocess as sp,shlex
from pathlib import Path
root=Path(__file__).resolve().parents[1]
raw=root/'data/raw'
# The manifest contains the exact invocations used in this review.
defs=dict(line.split('\t',1) for line in (root/'data/jobs.tsv').read_text().splitlines())
def run(key):
    args=shlex.split(defs[key])
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1')
    while '=' in args[0]:
        k,v=args.pop(0).split('=',1)
        env[k]=v
    args[0]='./'+args[0]
    print(key,defs[key],flush=True)
    tmp=raw/(key+'.part')
    log=raw/(key+'.stderr')
    attempt=raw/(key+'.stderr.pending')
    with tmp.open('w') as out, attempt.open('w') as err:
        rc=sp.run([sys.executable,'-B',str(root/'scripts/guard.py'),*args],stdout=out,stderr=err,env=env).returncode
    if rc:
        print(attempt.read_text()[-2000:],file=sys.stderr)
        attempt.replace(raw/(key+'.failed'))
        tmp.unlink(missing_ok=True)
        raise SystemExit(rc)
    tmp.replace(raw/(key+'.csv'))
    attempt.replace(log)
    print(log.read_text().splitlines()[-1],flush=True)
if __name__=='__main__':
    if len(sys.argv)<2:
        print('Select one or more tests by name',list(defs))
    for key in sys.argv[1:]:
        run(key)

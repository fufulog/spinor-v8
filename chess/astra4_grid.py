"""Paired runs. B2 before D1. Validation is disjoint from both test sets."""
import concurrent.futures,os,sys,subprocess,json,argparse
from astra4_train import tag
from astra4_prep import H,E
SEEDS=(11,23,37,43,59,67,79,97)
def grid(name):
    for seed in SEEDS:
        if name=='matched':
            for s in (1,-1):yield seed,s,16,5,1,'fixed'
        if name=='B':
            for s in [1,-1,0]:yield seed,s,16 if s else 0,0,1,'fixed'
        if name=='D':
            for s in [-1,1]:yield seed,s,32,0,1,'fixed'
        if name=='ablate' and seed in SEEDS[:4]:
            for s in (1,-1):
                for coin in [1,2,3,4]:yield seed,s,16,coin,1,'fixed'
                yield seed,s,16,0,0,'fixed'
                for sched in ('mixed','progressive'):yield seed,s,16,0,1,sched
            yield seed,0,0,0,0,'fixed'
        if name=='thin' and seed in SEEDS[:4]:
            for s in [1,-1]:yield seed,s,8,0,1,'fixed'
def run(j):
    seed,s,w,c,a,sch=j
    t=tag(s,w,seed,c,a,sch)
    dest=E/'port'
    dest.mkdir(exist_ok=True)
    if not (dest/(t+'.json')).exists():
        cmd=[sys.executable,'-B','astra4_train.py','--seed',str(seed),'--sg',str(s),'--width',str(w),'--coin',str(c),'--counts',str(a),'--sched',sch]
        with open(dest/(t+'.log'),'w') as log:
            subprocess.run(cmd,cwd=H,stdout=log,check=True)
    d=json.loads((dest/(t+'.json')).read_text())
    print(t,round(d['train_cpu'],2),*[round(x,6) for x in d['valid']],flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+');ap.add_argument('--jobs',type=int,default=6)
    args=ap.parse_args()
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for name in args.names:list(pool.map(run,grid(name)))

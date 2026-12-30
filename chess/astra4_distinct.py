"""Independent 199-game evaluation of the learned branch, plus fixed-bandwidth waves.
No selection, tuning, or gradient steps on the new data."""
from astra4_mirror import *
from astra4_pairs import compare
from astra4_prep import DT
import subprocess
FD=D/'fresh'
def prepare():
    rows=[a.split('\t') for a in (E/'fresh.tsv').read_text().splitlines()]
    games,noises,fens,cp,best=zip(*rows)
    if not (FD/'split.npz').exists():
        FD.mkdir(exist_ok=True)
        original=set(' '.join(l.split()[:4]) for l in (H/'data.txt').read_text().splitlines())
        take=np.array([' '.join(x.split()[:4]) not in original for x in fens])
        text=''.join(f"{i} 1 {f};{cp[i]};{best[i]}\n" for i,f in enumerate(fens))
        subprocess.run([D/'astra4_data',FD],input=text,text=True,check=True)
        np.savez(FD/'split.npz',game=np.unique(games,return_inverse=True)[1],noise=np.array(noises,float),take=take)
    r,ch,ix=getdata(FD)
    m=np.loadtxt(FD/'moves.tsv',usecols=(0,2,3,4),dtype='i')
    start=np.flatnonzero(np.r_[True,m[1:,0]!=m[:-1,0]])
    sizes=np.diff(np.r_[start,len(ch)])
    assert (np.add.reduceat(m[:,1],start)==1).all()
    assert np.array_equal(r['cp'],np.asarray(cp,'i'))
    assert np.array_equal(ch['term'],m[:,3])
    return r,ch,ix,m,start,sizes
def run(job):
    model,seed=job
    f=FD/f'{model}_{seed}.npz'
    if f.exists():return
    root,ch,splits,m,start,sizes=state
    p=root['cp']/400
    o=np.arange(len(root));q=np.arange(len(ch));truth=m[:,1]==1
    bc=1/(1+np.exp(-p));cache={}
    if model in ('role1','role2','mirror','unit'):
        t=np.zeros(4096) if model=='unit' else np.load(AC/f'{model}_s{seed}.npy')
        if model=='mirror':t=t[layout()]
        loops=[3,4,32]
        get=lambda n,data,idx:calc(t,idx,n,data=data)/SCALE
    else:
        k=4 if model.endswith('4') else 5
        s=1 if model[0]=='m' else -1
        t=np.load(PC/(tag(s,16,seed,k)+'.npy'))
        loops=[3,4]
        get=lambda n,data,idx:batch(t,idx,s,k,n,data=data)[:,-1].astype('d')*4.
    for n in loops:
        z=get(n,root,o)
        bce=bces(z/4,bc)
        sign=((np.round(z,9)>0)==(p>0)).astype(float)
        y=np.round(get(n,ch,q),6)
        y[m[:,3]==0]=0;y[m[:,3]==-1]=-1e7
        matches=y==np.repeat(np.minimum.reduceat(y,start),sizes)
        hit=matches[truth]/np.add.reduceat(matches,start)
        logit=-SCALE*y
        logit-=np.repeat(np.maximum.reduceat(logit,start),sizes)
        nll=np.log(np.add.reduceat(np.exp(logit),start))-logit[truth]
        cache.update({x+str(n):a for x,a in [('bce',bce),('sign',sign),('move',hit),('nll',nll)]})
    np.savez(f,**cache)
    print(model,seed,*[round(cache[k][splits['take']].mean(),7)for k in ['bce3','bce4','move3','move4']],flush=True)
def summarize(jobs):
    root,ch,splits,m,start,sizes=state
    x=collections.defaultdict(list)
    for name,k in jobs:
        with np.load(FD/f'{name}_{k}.npz') as f:x[name].append(dict(f))
    groups={'pooled':splits['take'],'clean':splits['take']&(splits['noise']==0),'noisy':splits['take']&(splits['noise']>0)}
    out={}
    for group,take in groups.items():
        ids=splits['game']
        masks={'bce':take,'move':take,'sign':take&(abs(root['cp'])>50),
          'nll':take&(sizes>1)&(np.minimum.reduceat(m[:,3],start)>=0)}
        row=out[group]={'averages':{},'paired':{}}
        for name,rows in x.items():
            stats=row['averages'][name]={}
            for k in rows[0]:
                arr=np.array([v[k][masks[k.rstrip('0123456789')]].mean() for v in rows])
                stats[k]=[arr.mean(),arr.std(ddof=1) if len(arr)>1 else 0.]
        def pair(name,a,b,i,j):
            q=row['paired'][name]={}
            for metric,mask in masks.items():
                aa=np.stack([z[metric+str(i)][mask]for z in x[a]])
                bb=np.stack([z[metric+str(j)][mask]for z in x[b]])
                if len(aa)==1:aa=np.repeat(aa,len(bb),axis=0)
                if len(bb)==1:bb=np.repeat(bb,len(aa),axis=0)
                if len(aa)==1:
                    d=aa[0]-bb[0]
                    q[metric]={'delta':d.mean(),'se':se(d,ids[mask]),'sd':0.}
                else:compare(q,aa,bb,metric,ids[mask])
        for name in x:pair(name+'.4-3',name,name,4,3)
        for a,b in [('mirror','role2'),('role1','role2'),('unit','role2'),('m4','m5'),('e4','e5'),('m4','e4')]:
            pair(a+'-'+b,a,b,3,3)
    (E/'distinct.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    state=prepare()
    jobs=[('unit',0)]+[(k,s)for k in ['role2','role1','mirror','m4','e4','m5','e5'] for s in SEEDS[:(4 if k in ('m4','e4','m5','e5') else 8)]]
    with ProcessPoolExecutor(int(sys.argv[1])) as p:list(p.map(run,jobs))
    summarize(jobs)

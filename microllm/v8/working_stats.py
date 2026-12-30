"""Reassemble per-position bands and bootstrap entire lookup files jointly."""
import numpy as np
from summarize import WORK, read, write, resample
root=WORK/'working'
def data(split,w):
    rows=read(root/f'{split}.{w}.csv')
    assert len(rows)%3==0
    keys=list(rows[0])[9:]
    n=len(rows)//3
    assert all(int(r['segment'])==j%3 and r['file']==rows[j//3*3]['file'] for j,r in enumerate(rows))
    d={k:np.array([float(r[k]) if r[k] else np.nan for r in rows]).reshape(n,3) for k in keys}
    d['id']=np.array([int(r['file']) for r in rows[::3]])
    d['use']=np.array([int(r['other'])>=0 for r in rows[::3]])
    d['label']=np.array([int(r['n']) for r in rows]).reshape(n,3)
    assert (d['label'].sum(axis=1)==4096).all()
    return d
def summarize(split):
    rows=[];available={}
    flags=set(int(i['file']) for i in read('runs/v6/corpus/flags_1500_0.csv')
              if i['split']==split and int(i['flagged']))
    for w in (1024,4096):
        if not (root/f'{split}.{w}.csv').exists():continue
        available[w]=data(split,w)
    for w,d in available.items():
        all_idx=np.ones(len(d['id']),dtype=bool)
        for use,idx in [('all',all_idx),('ext',d['use'])]:
            n=idx.sum();hist,_=resample(d['id'][idx],np.ones(n))
            keep=np.array([f not in flags for f in d['id'][idx]])
            def add(s,h,a,b,reference=d):
                if h==3:
                    x=(reference[a][idx]*d['label'][idx]).sum(axis=1)/4096
                    y=(d[b][idx]*d['label'][idx]).sum(axis=1)/4096
                else:
                    x=reference[a][idx,h];y=d[b][idx,h]
                gain=x-y
                assert np.isfinite(gain).all()
                lo,hi=np.quantile(hist@gain/n,[.025,.975])
                rows.append(dict(split=split,window=w,group=use,band=['0-1k','1-2k','2-4k','all'][h],
                         comparison=s,base=x.mean(),result=y.mean(),gain=gain.mean(),ci_lo=lo,ci_hi=hi,files=n,
                         wins=(gain>0).sum(),sensitivity=gain[keep].mean(),retained=keep.sum(),
                         max_regret_bits=float(np.max(-gain)*(4096 if h==3 else 2048 if h==2 else 1024))))
            comps=[('original',v) for v in ['fixed64','legacy','index','live','live_mix']]
            comps += [('legacy','index'),('index','live'),('legacy','live')]
            if use=='ext':
                comps+=[('original',v) for v in ['external','external_mix','wrong','wrong_mix','pair','pair_mix','bad_pair','bad_pair_mix','over_live']]
                comps+=[('live','pair'),('live','over_live'),('live','bad_over_live'),('external','pair'),
                        ('wrong','external'),('bad_pair','pair')]
            for h in (3,0,1,2):
                for a,b in comps:
                    add(a+'_to_'+b,h,a,b)
                if w==1024 and use=='ext' and 4096 in available:
                    other=available[4096]
                    assert (d['id']==other['id']).all() and (d['use']==other['use']).all()
                    add('original4k_to_pair1k',h,'original','pair',other)
                    add('original4k_to_safe1k',h,'original','over_live',other)
                    add('pair4k_to_pair1k',h,'pair','pair',other)
    return rows
if __name__=='__main__':
    results=summarize('val')+summarize('test')
    write(WORK/'working_paired.csv',results)
    for r in results:
        if r['band']=='all' and ((r['group']=='all' and r['comparison']=='original_to_live') or
              (r['group']=='ext' and r['comparison'] in ('original_to_pair','original4k_to_safe1k','wrong_to_external'))):
            print(r['split'],r['window'],r['comparison'],*[round(r[k],6)for k in ('base','result','gain','ci_lo','ci_hi')],r['wins'],r['files'])

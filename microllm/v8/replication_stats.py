"""Balanced source-stratified, paired file bootstrap with seed sensitivity."""
import numpy as np
from summarize import WORK, B, BOOT_SEED, vector, read, write
from replicate import NEW
from study import SEEDS, basename

def sample_weights(mask):
    g=np.random.default_rng(BOOT_SEED)
    H=np.zeros((B,len(mask)),dtype=np.float32)
    for group in (0,1):
        chosen=np.where(mask==group)[0]
        if len(chosen):
            H[:,chosen]=g.multinomial(len(chosen),np.ones(len(chosen))/len(chosen),size=B)
    test=np.nonzero(mask>=0)[0]
    return H/len(test)

def interval(x):
    return np.quantile(x,[.025,.975])

def main():
    tags=np.array([int(r['group']=='pr') for r in read(WORK/'challenge.csv')])
    assert len(tags)==1024 and tags.sum()==512
    all_data={}
    for seed in SEEDS+NEW:
        name=basename('small',seed,215,100)
        data=read(WORK/'replication'/f'{name}.csv')
        assert len(data)==len(tags) and all(i==int(r['row']) for i,r in enumerate(data))
        all_data[seed]={k:vector(data,k) for k in ('wide','joint215','joint64','swap','prior')}
    rows=[];by_seed=[]
    for group,mask in [('balanced',tags),('base',np.where(tags==0,0,-1)),('addition',np.where(tags==1,1,-1))]:
        selected=mask>=0
        H=sample_weights(mask)
        for seeds,name in [(NEW,'new'),(SEEDS,'original'),(SEEDS+NEW,'all')]:
            means={k:np.stack([all_data[seed][k] for seed in seeds]) for k in all_data[42]}
            rng=np.random.default_rng(BOOT_SEED+31)
            R=rng.multinomial(len(seeds),np.ones(len(seeds))/len(seeds),size=B)/len(seeds)
            for j,seed in enumerate(seeds):
                if name=='all':
                    by_seed.append(dict(group=group,seed=seed,**{k:v[j,selected].mean() for k,v in means.items()}))
            for a,b in [('wide','joint215'),('wide','swap'),('joint64','swap'),('joint215','swap'),
                        ('prior','joint215'),('wide','prior'),('wide','joint64')]:
                gain=means[a]-means[b]
                sampled=H@gain.T
                lo,hi=interval(sampled.mean(axis=1))
                slo,shi=interval((sampled*R).sum(axis=1))
                test=gain[:,selected]
                rows.append(dict(group=group,seeds=name,pair=f'{a}_to_{b}',baseline=means[a][:,selected].mean(),
                           candidate=means[b][:,selected].mean(),gain=test.mean(),lo=lo,hi=hi,seed_file_lo=slo,
                           seed_file_hi=shi,seed_wins=int((test.mean(axis=1)>0).sum()),seeds_n=len(seeds),
                           file_wins=int((test.mean(axis=0)>0).sum()),files_n=selected.sum()))
    write(WORK/'replication_summary.csv',rows)
    write(WORK/'replication_seeds.csv',by_seed)
    for r in rows:
        if r['seeds']=='new' and r['pair'] in ('wide_to_joint215','joint64_to_swap','wide_to_prior'):
            print(r['group'],r['pair'],*(round(float(r[k]),6) for k in ('baseline','candidate','gain','seed_file_lo','seed_file_hi')),r['seed_wins'])

if __name__=='__main__':
    main()

"""Pair models by file and position. Resample entire files with multiplicities.
Run from microllm. NumPy needs neither GPU nor any model libraries.
"""
from pathlib import Path
import csv
import numpy as np
from study import WORK, variants, SEEDS, basename
B = 10_000
BOOT_SEED = 27082026

def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))

def write(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def resample(files, weights, samples=B):
    """Return the file histogram for each paired strateless bootstrap draw."""
    k = len(files)
    gen = np.random.default_rng(BOOT_SEED)
    hist = gen.multinomial(k, np.ones(k)/k, size=samples).astype(np.float64)
    return hist, hist @ weights

def summarize(split, raw, windows, flags=True):
    fidx, inverse = np.unique(windows, return_inverse=True)
    exposure = np.bincount(inverse)
    hist, denom = resample(fidx, exposure)
    def total(data):
        return np.bincount(inverse, weights=data)
    keep = np.ones(len(windows), dtype=bool)
    if flags:
        exclude = [int(r['file']) for r in read('runs/v6/corpus/flags_1500_0.csv')
                   if r['split']==split and int(r['flagged'])]
        keep = ~np.isin(windows, exclude)
    def delta(name, base, new):
        a, b = np.asarray(raw[base]), np.asarray(raw[new])
        assert a.shape == b.shape and a.ndim==2 and a.shape[1]==len(windows)
        by_seed = a-b
        benefit = by_seed.mean(axis=0)
        sums = total(benefit)
        boot = (hist @ sums)/denom
        lo, hi = np.quantile(boot, [.025,.975])
        vals = dict(split=split,name=name,baseline=base,alternative=new,base_bpb=a.mean(),new_bpb=b.mean(),
                    improvement=benefit.mean(),ci_lo=lo,ci_hi=hi,files=len(fidx),
                    file_wins=int((sums>0).sum()),file_mean=(sums/exposure).mean(),
                    clean_sensitivity=benefit[keep].mean(),kept_windows=int(keep.sum()),
                    seed42=by_seed[0].mean(),seed137=by_seed[1].mean() if len(a)>1 else '')
        return {k: round(float(v),9) if isinstance(v,np.floating) else v for k,v in vals.items()}
    return delta

def vector(rows, field):
    out=np.array([float(r[field]) for r in rows])
    assert np.isfinite(out).all()
    return out

def replay(split, cohort):
    raw={}
    for name in ['small','small_hash','small_both','wide','wide_hash','hash','fv']:
        vals=read(WORK/'replay'/f'{name}.{split}.csv')[64:]
        assert all((i['file'],i['slot'],i['start'])==(j['file'],j['slot'],j['offset'])
                   for i,j in zip(vals,cohort,strict=True))
        raw[name]=[vector(vals,'bpb')]
        raw[name+'_off']=[vector(vals,'unplug')]
    d=summarize(split,raw,[int(r['file']) for r in cohort])
    return [d("replay_"+a+"_vs_"+b,a,b) for a,b in (
        ('wide','small_both'),('small','small_both'),('small_hash','small_both'),
        ('small','small_both_off'),('small_both','wide_hash'),('hash','small_both'))]

def report(split):
    cohort=read(WORK/'data'/f'{split}.csv')
    raw, per_seed, sums, contrasts={},[],[],replay(split,cohort)
    for spec in variants():
        family,seed,kib,pct=spec
        key=basename(*spec)
        for name in ['metrics','bridge']:
            stem=WORK/name/key
            if not stem.with_suffix('.json').exists():
                continue
            values=read(f'{stem}.{split}.csv')
            assert len(values)==len(cohort)
            assert [int(i['row']) for i in values]==list(range(len(values)))
            label=family+('_frozen' if name=='bridge' else f'_joint{pct}' if pct else '_plain')
            for field in list(values[0])[1:]:
                v=vector(values,field)
                raw.setdefault(label+'.'+field,{})[seed]=v
                per_seed.append(dict(split=split,variant=label,seed=seed,field=field,mean=v.mean(),
                                     low=v.min(),high=v.max()))
            if name=='bridge' and family+'_plain.core' in raw:
                assert np.max(np.abs(raw[label+'.core'][seed]-raw[family+'_plain.core'][seed]))<1e-8
    paired={k:np.stack([d[s] for s in SEEDS]) for k,d in raw.items() if set(d)==set(SEEDS)}
    for k,v in paired.items():
        sums.append(dict(split=split,measure=k,seed42=v[0].mean(),seed137=v[1].mean(),
                         mean=v.mean(),windows=v.shape[1]))
    paired_delta=summarize(split, paired, [int(i['file']) for i in cohort])
    def add(a,b):
        if a in paired and b in paired:
            contrasts.append(paired_delta(a+'_vs_'+b,a,b))
    for model in ('small','wide','r8bus','r4bus','r8','full'):
        plain=model+'_plain.'
        joint=model+'_joint100.'
        half=model+'_joint50.'
        post=model+'_frozen.'
        for col in ('post64','post256','post1024','mix','wrong','wrong_mix','q64','q256','q1024'):
            add(plain+'core',plain+col)
        for c in (joint,half):
            for col in ('core','on','mix'):
                add(plain+'core',c+col)
            add(c+'on',c+'half_on')
            add(c+'core',c+'wrong_mix')
        for col in ('calibration','orders','continuous','compiled','mix','wrong','wrong_mix'):
            add(plain+'core',post+col)
        for target in (plain+'post64',plain+'q64',joint+'on',half+'on',post+'continuous'):
            add(target,post+'compiled')
        add(joint+'on',half+'on')
        add(joint+'on',joint+'post256')
        add(joint+'on',joint+'post1024')
    for a,b in [('wide_plain.core','small_joint100.on'),('wide_plain.core','small_frozen.compiled'),
                ('r8_plain.core','r8bus_plain.core'),('r4bus_plain.core','r8bus_plain.core'),
                ('full_plain.core','r8bus_plain.core'),('full_plain.core','r4bus_plain.core'),
                ('full_plain.core','r8_plain.core'),('full_frozen.compiled','r8bus_frozen.compiled'),
                ('wide_frozen.compiled','r8bus_frozen.compiled')]:
        add(a,b)
    return contrasts,sums,per_seed

if __name__=="__main__":
    records=[report(a) for a in ('val','test')]
    for i,filename in enumerate(('paired.csv','means.csv','by_seed.csv')):
        rows=records[0][i]+records[1][i]
        write(WORK/filename,rows)
        print(filename,len(rows))

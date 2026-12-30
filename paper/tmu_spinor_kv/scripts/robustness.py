"""Eligibility, overlap exclusions, paired sensitivity and identifier counts."""
import csv, json, re
from collections import defaultdict
from statistics import mean
from analyze import read,write,group,ci,sign_p,raw,data
windows=[list(map(int,line.split())) for line in (data/'windows.tsv').read_text().splitlines()]
assert len(windows)==16
with (raw/'overlap.csv').open() as f: coverage=list(csv.DictReader(f))
assert len(coverage)==4*36
assert all(int(r['matched_of_64'])==64 for r in coverage if r['corpus']=='self')
rows=[]; deltas=[]
for sample,k in [('primary',16),('stride16',16),('stride4',4)]:
    omit=set()
    for source in ('self','long8k','v5','midtrain'):
        r=[z for z in coverage if z['sample']==sample and z['corpus']==source]
        assert len(r)==k
        touched=sorted(int(z['id'])for z in r if int(z['matched_of_64']))
        if source!='self':omit.update(touched)
        rows.append(dict(sample=sample,corpus=source,records=k,blocks=64*k,matched=sum(int(z['matched_of_64'])for z in r),
                         tail_matched=sum(int(z['matched_tail_of_32'])for z in r),affected_ids=' '.join(map(str,touched))))
    jobs=['docs_live','docs_frozen'] if sample=='primary' else ['legacy16'] if sample=='stride16' else []
    for key in jobs:
        table=group(read(key))
        for m,vals in table.items():
            if m==0: continue
            assert len(vals)==k==len(table[0])
            for exclude in (False,True):
                diff=[]
                for i,(a,b) in enumerate(zip(vals,table[0])):
                    assert int(a['doc'])==int(b['doc'])==i and a['offset']==b['offset']
                    if exclude and i in omit:continue
                    diff.append(float(a['bpb_tail'])-float(b['bpb_tail']))
                low,high=ci(diff)
                deltas.append(dict(test=key,arm=m,exclude_overlap=int(exclude),n=len(diff),tail_delta=round(mean(diff),9),
                                   lo=low,hi=high,worse=sum(z>0 for z in diff),sign_p=round(sign_p(diff),7)))
write('overlap',rows);write('sensitivity',deltas)
# Require p.<identifier> in the corresponding field position as a stricter check.
# Each field can be counted once, even in the permissive measure.
original=json.loads((data/'probes.json').read_text())
live=json.loads((data/'live_jobs.json').read_text())
out=[]
for family,x,y in [('P1','p1_fp16','p1_live'),('P1_nonce','p1_nonce_fp16','p1_nonce'),('P1_synthetic','jobs_fp16','jobs_live'),('Base','probe_fp16','probe_live'),('Base_nonce','probe_fp16','probe_nonce')]:
    meta=live if y.startswith('jobs_') else original
    arms=group(read(y));ids={r['id']for r in arms[0]}
    arms[-1]=[r for r in read(x)if r['id'] in ids]
    def metrics(arm):
        ans={}
        for z in arms[arm]:
            i=int(z['id'])
            b=bytes.fromhex(z['free_hex'])
            names=[n.encode() for n in meta[i]['names'][1:]]
            words=set(re.findall(rb'[a-zA-Z_][a-zA-Z_0-9]*',b))
            exact=re.findall(rb'\bp\.([a-zA-Z_][a-zA-Z_0-9]*)',b)
            hit=[int(n in words)for n in names]
            slots=[int(j<len(exact) and exact[j]==n) for j,n in enumerate(names)]
            ans[i]=(hit,slots,float(z['bpb']),int(exact[:3]==names))
        return ans
    ref=metrics(0)
    for mode in (-1,0,3,4):
        mm=metrics(mode)
        assert set(ref)==set(mm)
        changes=defaultdict(list);bpb=defaultdict(list)
        for i,item in mm.items():
            case=meta[i]['case']
            changes[case].append((sum(item[1])-sum(ref[i][1]))/3)
            bpb[case].append(item[2]-ref[i][2])
        low,high=ci([mean(v)for v in changes.values()])
        lo,hi=ci([mean(v)for v in bpb.values()])
        out.append(dict(dataset=family,mode=mode,episodes=len(mm),clusters=len(changes),fields=3*len(mm),anywhere=sum(sum(a[0])for a in mm.values()),
                        correct_slot=sum(sum(a[1])for a in mm.values()),first_three_ordered=sum(a[3]for a in mm.values()),
                        slot_delta_vs_bc5=round(mean(mean(v)for v in changes.values()),7),slot_lo=low,slot_hi=high,
                        bpb_delta_vs_bc5=round(mean(mean(v)for v in bpb.values()),7),bpb_lo=lo,bpb_hi=hi))
write('fields',out)

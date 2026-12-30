#!/usr/bin/env python3
"""Assemble paired quality, recall, and speed controls using only the Python standard library."""
from collections import defaultdict
from pathlib import Path
from statistics import median, mean
from math import comb, floor
import csv,random,json,re,sys
root=Path(__file__).resolve().parents[1]
data=root/'data'
raw=data/'raw'
strict='--strict' in sys.argv
def read(key,required=True):
    filename=raw/(key+'.csv')
    if not filename.exists():
        if strict and required: raise ValueError(filename)
        return []
    assert 'exit 0' in (raw/(key+'.stderr')).read_text(), key
    with filename.open() as f: return list(csv.DictReader(f))
def write(key,rows):
    if not rows:return
    with (data/(key+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
def group(rows,k='mode'):
    d=defaultdict(list)
    for r in rows:d[int(r[k])].append(r)
    return d
def pct(values,x):
    a=sorted(values); p=(len(a)-1)*x
    return a[floor(p)]+(a[min(len(a)-1,floor(p)+1)]-a[floor(p)])*(p-floor(p))
def ci(arr):
    # Sample documents (or repeated identifier clusters), not positions.
    n=len(arr); r=random.Random(8327633)
    means=[sum(r.choices(arr,k=n))/n for _ in range(20000)]
    return [round(pct(means,p),9) for p in (.025,.975)]
def sign_p(diff):
    w=sum(x<0 for x in diff); l=sum(x>0 for x in diff)
    return min(1.,2.*sum(comb(w+l,j) for j in range(min(w,l)+1))/2**(w+l))
def doc_report():
    out=[]
    live=group(read('docs_live'))
    fp=read('docs_fp16')
    if not live or not fp:return
    assert len(fp)==16 and sorted(live)==[0,3,4]
    for key in ['docs_t1','docs_q4','docs_frozen','docs_shuffled']:
        for rec in read(key):
            m=int(rec['mode'])
            if m<5: assert rec['trace']==live[m][int(rec['doc'])]['trace'], (key,rec['doc'],m)
    controls={'fp16':fp,'bc5':live[0],'live2':live[3],'live4':live[4]}
    for key,modes in [('docs_frozen',{5:'frozen2',6:'frozen4'}),('docs_shuffled',{7:'shuffled2',8:'shuffled4'}),('docs_dense',{0:'dense0',3:'dense2',4:'dense4'}),('docs_vector',{0:'fp_vec'}),('docs_texvec',{0:'tex_vec'})]:
        for m,rows in group(read(key)).items():
            if m in modes:controls[modes[m]]=rows
    for tag in ('vector','texvec'):
        batched=group(read('docs_'+tag))
        for r in read(tag+'_check'):
            if batched:
                assert r['trace']==batched[int(r['mode'])][0]['trace'], tag
    for k,g in controls.items():
        assert len(g)==16
        ref='fp16' if k in ('fp16','bc5') else 'bc5'
        if k=='fp_vec':ref='fp16'
        if k=='tex_vec':ref='fp_vec'
        if k=='dense2':ref='live2'
        if k=='dense4':ref='live4'
        r=controls[ref]
        assert all((a['offset'],a['doc'])==(b['offset'],b['doc'])for a,b in zip(r,g))
        assert len({z['record']for z in g})==16
        o=dict(arm=k,ref=ref,coarse_fraction=round(sum(int(a['coarse_eligible'])for a in g)/sum(int(a['eligible'])for a in g),6))
        for window,n in [('all',8192),('tail',4096)]:
            def diff(field):return [float(a[field])-float(b[field])for a,b in zip(g,r)]
            delta=diff('bpb_'+window); change=diff('hits_'+window)
            o[window+'_bpb']=round(mean(float(a['bpb_'+window])for a in g),9)
            o[window+'_delta']=round(mean(delta),9)
            o[window+'_lo'],o[window+'_hi']=ci(delta)
            o[window+'_worse']=sum(x>0 for x in delta)
            o[window+'_sign_p']=round(sign_p(delta),7)
            o[window+'_accuracy_pct']=round(mean(int(a['hits_'+window])for a in g)*100/n,6)
            o[window+'_net_hits']=int(sum(change))
        o['differing_traces']=sum(a['trace']!=b['trace'] for a,b in zip(g,r))
        out.append(o)
    write('documents',out)
    legacy=[]
    for key in ('legacy_fp16','legacy_bc5','legacy_frozen','p1_legacy','legacy16','legacy16_fp16'):
        for arm,rows in group(read(key)).items():
            legacy.append(dict(run=key,mode=arm,n=len(rows),all_bpb=mean(float(r['bpb_all'])for r in rows),tail_bpb=mean(float(r['bpb_tail'])for r in rows),acc=mean(int(r['hits_all'])for r in rows)/8192,tail_acc=mean(int(r['hits_tail'])for r in rows)/4096))
    write('legacy',legacy)
def probe_report():
    orig=json.loads((data/'probes.json').read_text())
    live=json.loads((data/'live_jobs.json').read_text())
    results=[];summary=[]
    jobs=['probe_fp16','probe_live','probe_nonce','probe_hot','probe_frozen','p1_fp16','p1_live','p1_nonce','p1_nonce_fp16','p1_hot','p1v2_fp16','p1v3_fp16','jobs_hot','jobs_fp16','jobs_live']
    for run in jobs:
        meta=live if run.startswith("jobs_") else orig
        gs=group(read(run))
        for mode,rows in gs.items():
            for kind in ('original','nonce','live'):
                selection=[r for r in rows if meta[int(r['id'])]['kind']==kind]
                if not selection:continue
                assert len(selection)==(18 if kind=='live' else 24) and len({z['id'] for z in selection})==len(selection)
                stats=[]
                for r in selection:
                    i=int(r['id']); z=meta[i]
                    teacher=bytes.fromhex(r['teacher_top1_hex'])
                    gen=bytes.fromhex(r['free_hex'])
                    gold=z['body'].encode()
                    assert len(gen)==len(teacher)==len(gold)==int(r['body_bytes'])
                    # This is a permissive count. A correct identifier anywhere in the greedy
                    # string counts, even if used in the wrong slot. No substring matches.
                    words=set(re.findall(rb'[a-zA-Z_][a-zA-Z_0-9]*',gen))
                    teacher_names=[]; gen_names=[]
                    for name in z['names']:
                        name=name.encode(); start=gold.index(name)
                        teacher_names.append(int(teacher[start:start+len(name)]==name))
                        gen_names.append(int(name in words))
                    stat=dict(run=run,kind=kind,mode=mode,case=z['case'],distance=z['distance'],bpb=float(r['bpb']),
                        hits=int(r['hits']),bytes=len(gold),teacher_names=sum(teacher_names),greedy_names=sum(gen_names),
                        greedy_fields=sum(gen_names[1:]),greedy_helpers=gen_names[0],all_names=int(all(gen_names)),
                        exact=int(gen==gold),coarse_header=int(r['coarse_header']))
                    results.append(stat);stats.append(stat)
                line=dict(run=run,kind=kind,mode=mode,n=len(stats),mean_bpb=round(mean(x['bpb']for x in stats),8))
                for dist in (4096,6144,7200):
                    line['bpb_'+str(dist)]=round(mean(x['bpb']for x in stats if x['distance']==dist),8)
                for k in ('hits','bytes','teacher_names','greedy_names','greedy_fields','greedy_helpers','all_names','exact'):
                    line[k]=sum(x[k]for x in stats)
                line['coarse_header_fraction']=mean(x['coarse_header'] for x in stats)/40
                summary.append(line)
    write('retrieval',summary);write('retrieval_cases',results)
def packed_report():
    outputs=[]
    for run in ('packed_fp16','packed_sim','packed_live'):
        for mode,rows in group(read(run),'arm').items():
            assert [int(r['job'])for r in rows]==[12,13,18,24]
            row=dict(run=run,mode=mode)
            for seg in ('prompt','ref','pad','total'):
                keys=[seg] if seg!='total' else ['prompt','ref','pad']
                def total(field,fn):
                    return sum(fn(r[k+'_'+field]) for r in rows for k in keys)
                n=total('n',int)
                row[seg+'_n']=n
                row[seg+'_bits']=round(total('bits',float),7)
                row[seg+'_bpb']=round(total('bits',float)/n,9)
                row[seg+'_hits']=total('hits',int)
                row[seg+'_accuracy_pct']=round(row[seg+'_hits']*100/n,6)
            assert row['total_n']==32768 and row['ref_n']==203
            outputs.append(row)
    write('packed',outputs)
def micro_report():
    summary=[]
    for run in ['micro','micro_repeat']:
        rs=read(run)
        if not rs:continue
        assert len(rs)==3*28*11
        assert max(float(r['relative_to_own_reference']) for r in rs)<.001
        for T in (8192,32768,65536):
            g=defaultdict(list)
            for r in rs:
                if int(r['T'])==T:g[(r['kernel'],int(r['splits']))].append(r)
            for (name,s),vals in sorted(g.items()):
                assert len(vals)==11
                us=[float(v['us'])for v in vals]
                summary.append(dict(run=run,context=T,kernel=name,splits=s,median_us=round(median(us),5),q25_us=round(pct(us,.25),5),q75_us=round(pct(us,.75),5),
                    relL2_vs_fp16=vals[0]['relL2_vs_FP16'],max_own_relative=max(float(v['relative_to_own_reference'])for v in vals)))
    write('micro_summary',summary)
    if not summary:return
    # Lock the first run's best partition for each format and validate on a new run.
    ratios=[]
    for t in (8192,32768,65536):
        train=[a for a in summary if a['run']=='micro' and a['context']==t]
        best=[min([a for a in train if a['kernel'] in variants],key=lambda a:a['median_us']) for variants in [('split_fp16','vector_fp16'),('split_tmu',),('split_sw',)]]
        for run in ('micro','micro_repeat'):
            tab={(a['kernel'],a['splits']):a['median_us']for a in summary if a['run']==run and a['context']==t}
            if not tab:continue
            z=dict(run=run,context=t,orig_fp_us=tab['attn_fp16',1],unroll_fp_us=tab['fp_unroll',1],orig_tmu_us=tab['attn_bc5_tmu',1])
            for name,arm in zip(('fp','tmu','sw'),best):
                key=arm['kernel'],arm['splits']
                z[name+'_name']=key[0];z[name+'_splits']=key[1];z[name+'_us']=tab[key]
            z['speedup']=round(z['fp_us']/z['tmu_us'],6)
            z['matched_8']=round(tab['vector_fp16',8]/tab['split_tmu',8],6)
            z['sw_vs_tmu']=round(z['sw_us']/z['tmu_us'],6)
            ratios.append(z)
    write('micro_selected',ratios)
def speed_report():
    summary=[]
    needed={'speed64','speed64_repeat','speed64_swpool','speed8_full','speed64_texrow'}
    needed.update('speed%d_%s'%(sz,tag) for sz in [8,32,64] for tag in ('vector','texvec','raw','point'))
    if strict: assert all((raw/(k+'.csv')).exists() for k in needed)
    for path in sorted(raw.glob('speed*.csv')):
        run=path.stem; rs=read(run)
        for mode,vals in group(rs).items():
            rates=[float(z['bytes_s'])for z in vals]
            assert len(rates)==(5 if run in ('speed64','speed64_repeat','speed64_swpool') else 7)
            assert all(int(z['tokens'])==255 for z in vals)
            summary.append(dict(run=run,mode=mode,n=len(rates),median=round(median(rates),4),q25=round(pct(rates,.25),4),q75=round(pct(rates,.75),4),ms=round(1000/median(rates),6)))
    write('speed',summary)
if __name__=='__main__':
    if strict:
        from controls import defs
        for name in defs:
            assert read(name),name
    doc_report(); probe_report(); packed_report(); micro_report(); speed_report()
    print('Updated aggregate files.')

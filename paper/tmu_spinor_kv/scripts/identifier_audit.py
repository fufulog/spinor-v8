"""Whole-identifier presence in source packs. No training text is retained."""
from pathlib import Path
from collections import Counter
import json,subprocess,csv,runpy
out=Path(__file__).resolve().parents[1]
micro=out.parents[1]/'microllm'
meta=json.loads((out/'data/probes.json').read_text())
case=runpy.run_path(str(micro/'v8/probe_8k_retrieval.py'))['PROBE_CASES']
types={x[0]:'class' for x in case}
types.update({m['names'][0]:m['kind']+'_helper' for m in meta})
types.update({n:m['kind']+'_field' for m in meta for n in m['names'][1:]})
cmd=['rg','--no-config','--no-filename','--no-line-number','-a','-o','-F','-w','--no-unicode','--color=never']
for name in types:cmd.extend(['-e',name])
seen=set()
with (out/'data/identifier_hits.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['corpus','type','names','names_present','matches'])
    for pack in ['blood_train_v5.bin','blood_v8_long8k.bin','blood_v8_midtrain_algo.bin','blood_v8_p1_graph8k.bin','blood_v8_p1_multiast_mix.bin']:
        proc=subprocess.Popen(cmd+[str(micro/'data'/pack)],stdout=subprocess.PIPE)
        counts=Counter(s.strip().decode('ascii')for s in proc.stdout)
        assert proc.wait() in (0,1) and set(counts).issubset(types)
        seen.update(counts)
        for tag in sorted(set(types.values())):
            hits=[counts[n] for n,t in types.items() if t==tag]
            w.writerow([pack,tag,len(hits),sum(x>0 for x in hits),sum(hits)])

import re
outrows=[]
for run in ['p1_nonce_fp16','p1_nonce','probe_fp16','probe_nonce']:
    with (out/'data/raw'/(run+'.csv')).open() as f:
        rows=[r for r in csv.DictReader(f) if int(r['id'])>=24]
    for mode in sorted(set(v['mode']for v in rows)):
        n=hit=episodes=exact=0
        for r in rows:
            if r['mode']!=mode:continue
            z=meta[int(r['id'])]
            gold=z['names'][1:]
            gen=bytes.fromhex(r['free_hex'])
            names=[w.decode('ascii')for w in re.findall(rb'\bp\.([a-zA-Z_][a-zA-Z_0-9]*)',gen)]
            if not set(z['names']).intersection(seen):
                episodes+=1
                exact+=int(gen==z['body'].encode())
            for i,word in enumerate(gold):
                if word in seen:continue
                n+=1
                hit+=int(i<len(names) and names[i]==word)
        outrows.append([run,mode,n,hit,episodes,exact])
with (out/'data/absent_fields.csv').open('w') as f:
    w=csv.writer(f); w.writerow(['run','mode','unseen_slots','correct','all_names_unseen_episodes','exact'])
    w.writerows(outrows)

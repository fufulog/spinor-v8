"""Sensitivity of the paired matches. Unit of resampling and randomization is the opening."""
from pathlib import Path
import json, collections, statistics, math
from astra4_prep import E
def randomize(groups):
    # Exact two-sided paired sign-flip test in integer half-points.
    h=collections.Counter({0:1});scale=1;k=0
    for z in groups:
        if z==0:continue
        k+=1
        nxt=collections.Counter()
        for a,n in h.items():
            nxt[a-z]+=n;nxt[a+z]+=n
        h=nxt
    return sum(b for a,b in h.items() if abs(a)>=abs(sum(groups)))/(2**k)
def inspect(folder):
    summary=json.loads((folder/'summary.json').read_text())
    starts=(folder/'openings.txt').read_text().splitlines()
    matches=collections.defaultdict(list)
    for l in (folder/'games.jsonl').open():
        g=json.loads(l)
        assert len(g['trace'])==g['plies'] and g['fen']==starts[g['opening']-1]
        label=g['candidate']+'_vs_'+g['opponent'];matches[label].append(g)
    assert set(matches)==set(summary)
    out={}
    for name,r in matches.items():
        s=summary[name]
        assert s['n']==len(r)==2*len(starts)
        assert sum(x['score'] for x in r)==s['points']
        assert all(x['score'] in (0.,.5,1.)for x in r)
        pairs=collections.defaultdict(list);seed=collections.defaultdict(list)
        times=collections.defaultdict(list)
        for g in r:
            if g.get('model_seed'):seed[g['model_seed']].append(g['score'])
            pairs[g['opening']].append(g)
            for x in g['trace']:
                if 'time'in x:times[x['player']].append(x)
        assert all({x['white'] for x in z}=={True,False} and len(z)==2 for z in pairs.values())
        delta=[int(2*(sum(x['score']for x in z)-1))for z in pairs.values()]
        assert sum(delta)/2+len(pairs)==s['points']
        a=[g for g in r if g['termination']=='ADJUDICATED']
        fix=sum(g['score']for g in r)-sum(g['score']for g in a)
        equal=sum(all(y['move']==x['move']for x,y in zip(z[0]['trace'],z[1]['trace'])) and z[0]['plies']==z[1]['plies'] for z in pairs.values())
        adj={'n':len(a),'as_draws':(fix+.5*len(a))/len(r),'worst':fix/len(r),'best':(fix+len(a))/len(r)}
        out[name]=dict(n=len(r),wdl=s['wdl'],points=s['points'],score=s['points']/len(r),
                bootstrap=s['pair_interval'],pair_se=statistics.stdev(delta)/(4*math.sqrt(len(delta))),
                pair_signflip=randomize(delta),net_pairs=[delta.count(x)for x in (-2,-1,0,1,2)],same_game=equal,
                seeds={i:[sum(v),len(v)]for i,v in sorted(seed.items())},
                seed_sd=statistics.stdev(statistics.mean(v)for v in seed.values())if len(seed)>1 else None,
                adjudicated=adj,ending=s['endings'],clock=s['clock'],median=s['median'])
        print(folder.name,name,s['wdl'],s['points'],round(out[name]['score'],5),s['pair_interval'],
            round(out[name]['pair_signflip'],6),round(adj['as_draws'],5),equal)
    return out
def main():
    d={}
    for p in sorted(E.glob('*/summary.json')):d[p.parent.name]=inspect(p.parent)
    (E/'games_summary.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()

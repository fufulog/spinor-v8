"""Paired estimates by engine seed and held-out games. Includes same-sized local control."""
from astra4_followup import *
def compare(obj,left,right,metric,gameid):
    n=min(len(left),len(right));x=left[:n]-right[:n]
    s=-1 if metric in ('bce','nll') else 1
    obj[metric]=dict(delta=x.mean(),sd=x.mean(1).std(ddof=1),se=se(x.mean(0),gameid),
           seed=x.mean(1).tolist(),better=int((s*x.mean(1)>0).sum()))
def metrics(group,seeds,ids):
    names=[f'{group}_s{k}' for k in seeds]
    rows=[json.loads((AC/(x+'.json')).read_text())for x in names];res={}
    for key in ('cpu','wall','active'):
        vals=[r[key]for r in rows];res[key]=[np.mean(vals),np.std(vals,ddof=1)]
    for goal in [.452,.4515,.451,.4505,.45]:
        success=[next((q for q in row['curve']if q[3]<goal),None) for row in rows]
        good=[q for q in success if q is not None]
        res[str(goal)]=[len(good),np.median(good,axis=0).tolist() if good else []]
    for n in ['1','2','3','4','5','6','8','32']:
        res[n]={}
        for metric in ids:
            x=[r['test'][n]['worker'][metric] for r in rows]
            res[n][metric]=[np.mean(x),np.std(x,ddof=1)]
    stored=[]
    for name in names:
        with np.load(D/('results_'+name+'.npz'))as cache:stored.append(dict(cache))
    x={k:np.stack([a[k]for a in stored]) for k in stored[0]}
    return res,x
def details():
    output={'response':{},'port':{},'contrasts':{}}
    g=output['response'];paired=output['contrasts']
    id=ID[2000:];mid=SPLIT['game'][MOV[2000:]];filt=(SIZE>1)&(np.minimum.reduceat(M[:,3],BEG)!=-1)
    ids=dict(bce=id,move=mid,nll=mid[filt[2000:]],sign=id[np.abs(ROOT['cp'][I[2000:]])>50])
    data={}
    for group in ['role1','role2','mirror','role1b','role2b']:
        g[group],data[group]=metrics(group.rstrip('b'),NEW if group.endswith('b') else SEEDS,ids)
    for i,j in [('role1','role2'),('role1b','role2b'),('mirror','role2')]+[(z,z) for z in g]:
        for a,b in ([(3,3),(4,4),(32,32)] if i!=j else [(4,3),(32,4)]):
            nm=f'{i}.{a}-{j}.{b}';row=paired[nm]={}
            for k in ids:compare(row,data[i][k+str(a)],data[j][k+str(b)],k,ids[k])
    for sign in ['m','e']:
        keys=['16_c0_a1','16_c1_a1','16_c4_a1','16_c5_a1','16_c0_a0']
        cache={}
        for key in keys:
            n=8 if key in [keys[0],keys[3]] else 4
            rows=[dict(np.load(D/f'{sign}{key}_fixed_s{seed}.npz')) for seed in SEEDS[:n]]
            cache[key]={k:np.stack([z[k][:,0]for z in rows]).astype('d')for k in rows[0]}
        for i,j in [(0,3),(2,3),(2,1),(0,1),(0,4)]:
            row=output['port'][sign+keys[i]+'-'+keys[j]]={}
            for k in ['bce','move']:compare(row,cache[keys[i]][k],cache[keys[j]][k],k,ids[k])
    for x in ['contrasts','port']:
        for nm,row in output[x].items():
            print(nm,*[k+':'+','.join(f'{z[x]:.7f}'for x in ('delta','sd','se'))for k,z in row.items() if k!='sign'])
    (E/'paired.json').write_text(json.dumps(output,indent=1)+'\n')
if __name__=='__main__':details()

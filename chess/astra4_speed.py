"""Interleaved same-core replay of the three compressed training paths."""
from astra4_mirror import *
def trial(seed):
    rng=np.random.default_rng(seed+110)
    train=SPLIT['train'];val=SPLIT['valid'][:5000];bs=512;steps=3*(len(train)//bs)
    ids=layout(); names=['role2','role1','mirror']
    ms=[np.zeros(k) for k in (8192,4096,4096)]
    vs=[m.copy()for m in ms]; ts=[m.copy()for m in ms]
    wt=[0.]*3;ct=[0.]*3;curve=[[]for _ in names];i=0
    def check():
        for j,t in enumerate(ts):
            pred=calc(t[ids] if j==2 else t,val)
            curve[j].append([i,wt[j],ct[j],bces(pred/(4*SCALE),y_from(val)).mean()])
    for epoch in range(3):
        for batchid in rng.permutation(train)[:len(train)//bs*bs].reshape(-1,bs):
            if i%100==0:check()
            i+=1;rate=.035*(.05+.95*math.cos(.5*math.pi*i/steps)**2)
            for h in range(3):
                j=(i+h+seed)%3
                t=ts[j];m=ms[j];v=vs[j]
                start=time.perf_counter();cpu=time.process_time()
                loss,g=calc(t[ids]if j==2 else t,batchid,3,True)
                if j==2:g=np.bincount(ids,weights=g,minlength=len(t))
                m=.9*m+.1*g;v=.999*v+.001*g*g
                t-=rate*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
                wt[j]+=time.perf_counter()-start;ct[j]+=time.process_time()-cpu
                ts[j]=t;ms[j]=m;vs[j]=v
    check()
    out={}
    for j,name in enumerate(names):
        saved=np.load(AC/f'{name}_s{seed}.npy')
        assert np.array_equal(saved,ts[j])
        out[name]=dict(wall=wt[j],cpu=ct[j],curve=curve[j],equal=True)
    print(seed,ct,flush=True)
    return out
if __name__=='__main__':
    assert len(os.sched_getaffinity(0))==1
    output={'cpu':list(os.sched_getaffinity(0))[0],'trials':{}}
    for s in SEEDS:output['trials'][s]=trial(s)
    for a in ('role2','role1','mirror'):
        d=output[a]={}
        for key in ('wall','cpu'):
            q=np.array([x[a][key]for x in output['trials'].values()])
            d[key]=[q.mean(),q.std(ddof=1)]
        for goal in (.452,.4515,.451):
            hits=[next((v[:3]for v in z[a]['curve'] if v[-1]<goal),None)for z in output['trials'].values()]
            x=[v for v in hits if v is not None]
            d[str(goal)]=[len(x),np.median(x,axis=0).tolist()if x else []]
    (E/'speed.json').write_text(json.dumps(output,indent=2)+'\n')

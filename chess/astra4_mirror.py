"""Test another geometry-driven D1 compression, independent of role removal.
Train in log det. Each orbit of two reflected (from,to) entries has one value.
"""
from astra4_admit import *
from astra4_prep import H
def layout():
    i=np.arange(8192);a=i//64%64;b=i%64
    f=(a%8>=4)*7
    m=(i//4096)*2048+(a//8)*256+((a^f)%8)*64+(b^f)
    assert np.array_equal(m,m[i^455])
    assert (np.bincount(m)==2).all()
    return m
def run(seed):
    ix=layout()
    name=f'mirror_s{seed}'
    if (AC/(name+'.json')).exists():return
    rng=np.random.default_rng(seed+110)
    t=np.zeros(4096);m=np.zeros_like(t);v=np.zeros_like(t)
    train=SPLIT['train'];val=SPLIT['valid'][:5000];bs=512;steps=3*(len(train)//bs)
    wall=cpu=0.;curve=[];i=0
    for epoch in range(3):
        for batchid in rng.permutation(train)[:len(train)//bs*bs].reshape(-1,bs):
            if i%100==0:curve.append([i,wall,cpu,bces(calc(t[ix],val)/(4*SCALE),y_from(val)).mean()])
            start=time.perf_counter();ct=time.process_time()
            loss,allg=calc(t[ix],batchid,3,True)
            g=np.bincount(ix,weights=allg,minlength=len(t))
            i+=1;rate=.035*(.05+.95*math.cos(.5*math.pi*i/steps)**2)
            m=.9*m+.1*g;v=.999*v+.001*g*g
            t-=rate*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
            wall+=time.perf_counter()-start;cpu+=time.process_time()-ct
    curve.append([i,wall,cpu,bces(calc(t[ix],val)/(4*SCALE),y_from(val)).mean()])
    np.save(AC/(name+'.npy'),t)
    stats=dict(roles=2,mirror=True,seed=seed,steps=i,wall=wall,cpu=cpu,curve=curve,active=int(sum(v>0)),
        rms=float(np.sqrt((t[v>0]**2).mean())),min_log_weight=t.min(),max_log_weight=t.max())
    trajectory(name,t[ix],stats)
if __name__=='__main__':
    with ProcessPoolExecutor(int(sys.argv[1])) as p:list(p.map(run,SEEDS))

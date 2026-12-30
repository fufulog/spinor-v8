"""Report the port ablations, loop curves and paired game-cluster standard errors."""
from astra4_train import *
from astra4_grid import grid,SEEDS
from concurrent.futures import ProcessPoolExecutor
import collections,statistics
PC=E/'port'
I=np.r_[SPLIT['original'],SPLIT['test']]
Y=y_from(I)
ID=SPLIT['game'][I]
MOV=SPLIT['move']
M=np.loadtxt(D/'moves.tsv',usecols=(0,2,3,4),dtype=int)
BEG=np.flatnonzero(np.r_[True,np.diff(M[:,0])!=0])
SIZE=np.diff(np.r_[BEG,len(M)])
assert np.array_equal(M[BEG,0],MOV)
assert (np.add.reduceat(M[:,1],BEG)==1).all()
QUIET=(np.add.reduceat(M[:,1]*M[:,2],BEG)>0)
def movehit(pred,terminal=True):
    """Fractional uniform ties. Match legacy mate override. Optional full terminal readout."""
    if pred.ndim==1:pred=pred[:,None]
    pred=np.round(np.asarray(pred,dtype='d'),6)
    pred[M[:,3]==-1]=-1.e8
    if terminal:pred[M[:,3]==0]=0
    best=np.minimum.reduceat(pred,BEG,axis=0)
    t=pred==np.repeat(best,SIZE,axis=0)
    hit=np.add.reduceat(t*M[:,1:2],BEG,axis=0)/np.add.reduceat(t,BEG,axis=0)
    return hit
def se(z,ids):
    z=np.asarray(z,'d')
    g=np.bincount(ids,z-z.mean())
    n=np.unique(ids).size
    return float(np.sqrt(n/(n-1)*np.dot(g,g))/len(z))
def calibrate(val,test):
    """Intercept + slope fitted on worker 12 only. Merely a diagnosis."""
    y=y_from(SPLIT['valid'])
    c=np.array([0.,0.])
    x=np.column_stack([np.ones(len(val)),val])
    for _ in range(25):
        l=np.clip(x@c,-45,45)
        p=1/(1+np.exp(-l))
        grad=x.T@(p-y)
        d=np.linalg.solve((x.T*(p*(1-p)))@x+1e-7*np.eye(2),grad)
        base=bces(l,y).mean()
        while bces(x@(c-d),y).mean()>base+1e-14:d*=.5
        c-=d
        if np.linalg.norm(d)<1.e-9:break
    assert np.linalg.norm(x.T@(1/(1+np.exp(-(x@c)))-y))/len(y)<1e-8
    return c.tolist(),test*c[1]+c[0]
def profile(w,s,coin,counts,loops=16,full=True):
    # Final results use test by worker, with the original rows retained separately.
    z=batch(w,I,s,coin,loops,counts)
    bc=bces(z,Y[:,None])
    data={}
    for key,sl in [('worker',slice(2000,None)),('legacy',slice(0,2000))]:
        y=ROOT['cp'][I[sl]]
        ok=np.abs(y)>50
        su=np.mean((z[sl][ok]>0)==(y[ok,None]>0),axis=0)
        data[key]=dict(n=len(y),eligible=int(ok.sum()),bce=bc[sl].mean(0).tolist(),sign=su.tolist(),
                       mean=z[sl].mean(0,dtype='d').tolist(),std=z[sl].std(0,dtype='d').tolist())
    if not full:return data
    validation=batch(w,SPLIT['valid'],s,coin,4,counts)
    cal=[]
    for n in (2,3):
        coeff,q=calibrate(validation[:,n],z[2000:,n]);cal.append(dict(intercept=coeff[0],slope=coeff[1],bce=bces(q,Y[2000:]).mean()))
    data['calibrated']=cal
    local=batch(w[:LOCAL],I,s,coin,1,counts)[:,0]
    data['disable']=float(bces(local[2000:],Y[2000:]).mean())
    if len(w)>LOCAL and coin!=5:
        _,err,raw=batch(w,I[:1024],s,coin,16,counts,trace=True)
        data['norm_max']=float(err.max());data['raw_multiplier']=raw.tolist()
    # classifier and moves under same step, n=3,4. Repeated state is never reset between depths.
    pred=batch(w,np.arange(len(CHILD)),s,coin,4,counts,data=CHILD)
    hit=movehit(pred);old=movehit(pred,False)
    for key,sl in [('worker',slice(2000,None)),('legacy',slice(0,2000)),('first1000',slice(0,1000))]:
        data.setdefault(key,{}).update(move=hit[sl].mean(0).tolist(),mateonly=old[sl].mean(0).tolist(),
                          quiet=hit[sl][QUIET[sl]].mean(0).tolist(),nquiet=int(QUIET[sl].sum()))
    return data,dict(bce=bc[2000:,2:4].astype('f'),move=hit[2000:,2:4].astype('f'))
def recalibrate(job):
    seed,s,wid,c,a,sch=job
    t=tag(s,wid,seed,c,a,sch)
    dest=E/'eval'/(t+'.json')
    d=json.loads(dest.read_text())
    w=np.load(PC/(t+'.npy'))
    val=batch(w,SPLIT['valid'],s,c,4,a)
    te=batch(w,SPLIT['test'],s,c,4,a)
    for n in (2,3):
        coefficients,pred=calibrate(val[:,n],te[:,n])
        d['calibrated'][n-2]=dict(intercept=coefficients[0],slope=coefficients[1],bce=bces(pred,Y[2000:]).mean())
    dest.write_text(json.dumps(d,indent=1)+'\n')
def evaluate(job):
    seed,s,wid,c,a,sch=job
    t=tag(s,wid,seed,c,a,sch)
    dest=E/'eval';dest.mkdir(exist_ok=True)
    if (dest/(t+'.json')).exists():return
    w=np.load(PC/(t+'.npy'))
    d,stats=profile(w,s,c,a)
    np.savez(D/(t+'.npz'),**stats)
    (dest/(t+'.json')).write_text(json.dumps(d,indent=1)+'\n')
    print(t,*[round(y,6) for y in d['worker']['bce'][2:4]],*[round(y,5) for y in d['worker']['move'][2:4]],flush=True)
def loadtag(t):
    return json.loads((E/'eval'/(t+'.json')).read_text()),json.loads((PC/(t+'.json')).read_text()),np.load(D/(t+'.npz'))
def report(names):
    groups=collections.defaultdict(list)
    for name in names:
        for seed,s,wid,c,a,sch in grid(name):
            k=tag(s,wid,seed,c,a,sch)
            groups[k.rsplit('_s',1)[0]].append(k)
    summary={};store={}
    for key,runs in groups.items():
        rows=[loadtag(x) for x in runs]
        def ar(fun):return np.asarray([fun(d,j) for d,j,_ in rows])
        res=dict(seeds=[j['args']['seed'] for d,j,_ in rows],params=rows[0][1]['params'])
        def put(k,a):res[k]=dict(avg=np.mean(a,0).tolist(),sd=np.std(a,0,ddof=1).tolist())
        for sl in ('legacy','worker'):
            for feat in ('bce','sign','move','quiet','mateonly','mean','std'):
                put(sl+'_'+feat,ar(lambda d,j:d[sl][feat]))
        put('first1000',ar(lambda d,j:d['first1000']['mateonly']))
        for field in ['train_wall','train_cpu']:put(field,ar(lambda d,j:j[field]))
        put('disabled',ar(lambda d,j:d['disable']))
        put('cal_bce',ar(lambda d,j:[r['bce'] for r in d['calibrated']]))
        put('calibration',ar(lambda d,j:[[r['slope'],r['intercept']] for r in d['calibrated']]))
        if 'norm_max' in rows[0][0]:
            res['max_norm']=float(ar(lambda d,j:d['norm_max']).max())
            put('multiplier',ar(lambda d,j:d['raw_multiplier']))
        for threshold in [.445,.4445,.444]:
            first=[next((x[:3] for x in j['curve'][1:] if x[-1]<threshold),None) for _,j,_ in rows]
            crosses=[t for t in first if t]
            res['below_'+str(threshold)]=dict(n=len(crosses),medians=np.median(crosses,0).tolist() if crosses else None)
        store[key]={m:np.stack([z[m] for _,_,z in rows]).astype('d') for m in ['bce','move']}
        summary[key]=res
        print(key,len(rows),*[round(res['worker_bce']['avg'][i],6) for i in (0,1,2,3,4,7,15)],*[round(z,4) for z in res['worker_move']['avg'][2:]],round(res['disabled']['avg'],6),flush=True)
    contrasts={}
    def compare(label,a,b,na,nb):
        out={}
        for metric,ids in [('bce',ID[2000:]),('move',SPLIT['game'][MOV[2000:]])]:
            k=min(len(store[a][metric]),len(store[b][metric]))
            z=store[a][metric][:k,:,na-3]-store[b][metric][:k,:,nb-3]
            out[metric]=dict(delta=z.mean(),sd_seed=z.mean(1).std(ddof=1),se_game=se(z.mean(0),ids),
                delta_by_seed=z.mean(1).tolist(),win_seeds=int((z.mean(1)*(1 if metric=='move' else -1)>0).sum()))
        contrasts[label]=out
    for key in store:
        compare(key+'_4-3',key,key,4,3)
        if key[0] in 'me' and key.endswith('a1_fixed'):
            compare(key+'_local',key,'l0_c0_a1_fixed',3,3)
    for side in ['m','e']:
        k=side+'16_c0_a1_fixed'
        for j in ['32_c0_a1_fixed','8_c0_a1_fixed','16_c1_a1_fixed','16_c2_a1_fixed','16_c3_a1_fixed','16_c4_a1_fixed','16_c0_a0_fixed','16_c5_a1_fixed']:
            if side+j in store:compare(k+'-vs-'+j,k,side+j,3,3)
    compare('M-E','m16_c0_a1_fixed','e16_c0_a1_fixed',3,3)
    (E/'port_summary.json').write_text(json.dumps(dict(groups=summary,contrasts=contrasts),indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--report',action='store_true')
    p.add_argument('--jobs',type=int,default=4);a=p.parse_args()
    if a.report:report(a.names)
    else:
        with ProcessPoolExecutor(a.jobs) as pool:
            for name in a.names:list(pool.map(evaluate,grid(name)))

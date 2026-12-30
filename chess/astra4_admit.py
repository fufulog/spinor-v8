"""Fit the positive determinant of a split-Clifford reply edge. No priors from other fits.
The two channels are mover/opponent. Tying them identifies the even subalgebra.
Fit only the exact quotient to avoid pointless rotations; test real blocks separately."""
from astra4_eval import *
from astra4_static import KEYS
import ctypes as ct
api2=ct.CDLL(str(D/'astra4_admit.so'))
api2.admit.argtypes=[vp,vp,ci,ci,vp,ci,vp,vp];api2.admit.restype=ct.c_double
AC=E/'admit';AC.mkdir(exist_ok=True)
SCALE=math.log(2)*1.75
def calc(theta,ix,n=3,train=False,data=ROOT):
    ix=np.ascontiguousarray(ix,'i');w=np.ascontiguousarray(np.exp(theta),'d')
    assert len(w) in (4096,8192) and w.ndim==1
    val=None if train else np.empty(len(ix),'d')
    dw=np.empty_like(w) if train else None
    loss=api2.admit(ptr(data),ptr(ix),len(ix),len(w)//4096,ptr(w),n,ptr(val),ptr(dw))
    if train:return loss,dw
    return val
def check():
    w=np.zeros(4096)
    v=np.load(D/'response.npz');test={}
    for n in [1,2,3,4,5,6,8,32]:
        x=calc(w,I,n)/SCALE
        y=v['z'][:,KEYS.index('31.'+str(n) if n<32 else '31')]
        err=abs(x-y)
        print('parity',n,err.max(),sum(err>1e-9),flush=True)
        test['parity'+str(n)]=err.max()
        if err.max()>1e-8:
            i=I[err.argmax()];print('bad index',i,x[err.argmax()],y[err.argmax()])
            raise ArithmeticError('C++ occupancy mismatch')
    rng=np.random.default_rng(2142)
    for roles in [1,2]:
        rng=np.random.default_rng(602);ix=SPLIT['train'][:512]
        t=rng.normal(0,.35,4096*roles)
        for n in (1,3,4,32):
            loss,g=calc(t,ix,n,True)
            def fun(v):
                return bces(calc(v,ix,n)/(4*SCALE),y_from(ix)).mean()
            assert abs(loss-fun(t))<1e-12
            errors=[]
            for k in range(5):
                direction=rng.normal(size=len(t));e=1.e-5
                df=(fun(t+e*direction)-fun(t-e*direction))/(2*e)
                errors.append(abs(df-g@direction))
            print('direction',roles,n,max(errors),flush=True)
            assert max(errors)<1e-8
            test[f'grad{roles}_{n}']=max(errors)
    (E/'admit_check.json').write_text(json.dumps(test,indent=2)+'\n')
def measures(theta,n):
    z=calc(theta,I,n)/SCALE;bc=bces(z/4,Y)
    cp=ROOT['cp'][I];ok=np.abs(cp)>50
    sign=(np.round(z,10)>0)==(cp>0)
    child=calc(theta,np.arange(len(CHILD)),n,data=CHILD)
    hit=movehit(child/SCALE)[:,0]
    l=-child;l[M[:,3]==0]=0.
    l-=np.repeat(np.maximum.reduceat(l,BEG),SIZE)
    nll=np.log(np.add.reduceat(np.exp(l),BEG))-l[M[:,1]==1]
    filt=(SIZE>1)&(np.minimum.reduceat(M[:,3],BEG)!=-1)
    out={}
    for name,mask,mv in [('legacy',np.arange(len(I))<2000,np.arange(len(MOV))<2000),('worker',np.arange(len(I))>=2000,np.arange(len(MOV))>=2000)]:
        out[name]=dict(bce=bc[mask].mean(),sign=sign[mask&ok].mean(),move=hit[mv].mean(),nll=nll[mv&filt].mean())
    return out,dict(bce=bc[2000:],sign=sign[2000:][ok[2000:]].astype('d'),move=hit[2000:],nll=nll[2000:][filt[2000:]])
def trajectory(name,theta,stats):
    tests={};cache={}
    for n in [1,2,3,4,5,6,8,32]:
        d,ev=measures(theta,n)
        tests[n]=d
        if n in (3,4,32):
            for k,z in ev.items():cache[k+str(n)]=z
    stats['test']=tests
    np.savez(D/('results_'+name+'.npz'),**cache)
    (AC/(name+'.json')).write_text(json.dumps(stats,indent=1)+'\n')
    print(name,*[round(tests[n]['worker'][k],7) for k in ['bce','move','nll'] for n in [3,4,32]],flush=True)
def train_admit(job):
    roles,seed=job
    name=f'role{roles}_s{seed}'
    if (AC/(name+'.json')).exists():return
    rng=np.random.default_rng(seed+110)
    t=np.zeros(4096*roles)
    train=SPLIT['train']; val=SPLIT['valid'][:5000];bs=512;epochs=3;steps=epochs*(len(train)//bs)
    m=np.zeros_like(t);v=np.zeros_like(t)
    wall=cpu=0.;curve=[];i=0
    for epoch in range(epochs):
        for ix in rng.permutation(train)[:len(train)//bs*bs].reshape(-1,bs):
            if i%100==0:curve.append([i,wall,cpu,bces(calc(t,val)/(4*SCALE),y_from(val)).mean()])
            start=time.perf_counter();ct=time.process_time()
            loss,g=calc(t,ix,3,True)
            i+=1
            rate=.035*(.05+.95*math.cos(.5*math.pi*i/steps)**2)
            m=.9*m+.1*g;v=.999*v+.001*g*g
            t-=rate*(m/(1-.9**i))/(np.sqrt(v/(1-.999**i))+1e-8)
            wall+=time.perf_counter()-start;cpu+=time.process_time()-ct
    curve.append([i,wall,cpu,bces(calc(t,val)/(4*SCALE),y_from(val)).mean()])
    np.save(AC/(name+'.npy'),t)
    stats=dict(roles=roles,seed=seed,steps=i,wall=wall,cpu=cpu,curve=curve,active=int(sum(v>0)),
        rms=float(np.sqrt((t[v>0]**2).mean())),min_log_weight=t.min(),max_log_weight=t.max())
    trajectory(name,t,stats)
def report():
    ids=ID[2000:];mid=SPLIT['game'][MOV[2000:]]
    filt=(SIZE>1)&(np.minimum.reduceat(M[:,3],BEG)!=-1)
    xid=dict(bce=ids,move=mid,nll=mid[filt[2000:]],sign=ids[np.abs(ROOT['cp'][I[2000:]])>50])
    output={};data={}
    for r in [0,1,2]:
        names=['unit'] if not r else [f'role{r}_s{x}' for x in SEEDS]
        rows=[json.loads((AC/(name+'.json')).read_text()) for name in names]
        output[r]=o={}
        if r:
            for k in ['cpu','wall','active','rms']:
                vals=[z[k] for z in rows]
                o[k]=dict(mean=np.mean(vals),sd=np.std(vals,ddof=1))
        data[r]={}
        for n in ['1','2','3','4','5','6','8','32']:
            o[n]={}
            for k in ('bce','sign','move','nll'):
                a=np.array([z['test'][n]['worker'][k] for z in rows])
                o[n][k]=[a.mean(),a.std(ddof=1) if r else 0.]
                if n in ['3','4','32']:
                    data[r][k+n]=np.stack([np.load(D/('results_'+name+'.npz'))[k+n] for name in names])
            print(r,n,*[round(v[0],6) for v in o[n].values()])
    pairs=output['paired']={}
    for a,i,b,j in [(r,4,r,3) for r in (0,1,2)]+[(1,3,2,3),(1,32,2,32),(0,32,1,32)]:
        q=pairs[f'r{a}n{i}-r{b}n{j}']={}
        for k in xid:
            diff=data[a][k+str(i)]-data[b][k+str(j)]
            q[k]=dict(delta=diff.mean(),sd_seed=diff.mean(1).std(ddof=1) if len(diff)>1 else 0.,se_game=se(diff.mean(0),xid[k]),by_seed=diff.mean(1).tolist())
    (E/'admit_summary.json').write_text(json.dumps(output,indent=1)+'\n')
if __name__=='__main__':
    if '--report' not in sys.argv:
        check()
        if '--check' in sys.argv:sys.exit()
        trajectory('unit',np.zeros(4096),dict(roles=0))
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 5) as pool:
            list(pool.map(train_admit,[(r,seed) for seed in SEEDS for r in [1,2]]))
    report()

"""Check another B2 reading: same physical span, smaller discretization step.
Both branches of a fractional Grover coin, plus an exact matrix-exponential endpoint."""
from astra4_eval import *
import ctypes as ct
sp=ct.CDLL(str(D/'astra4_span.so'))
sp.span.argtypes=[vp,vp,ci,vp,ci,ci,ci,ci,vp];sp.span.restype=None
def predict(w,ix,s,n,branch=1,data=ROOT):
    ix=np.ascontiguousarray(ix,'i'); z=np.empty(len(ix),'f')
    sp.span(ptr(data),ptr(ix),len(ix),ptr(w),16,s,n,branch,ptr(z))
    return z.astype('d')
def exact(w,ix,s,branch):
    # Independent double precision exponential action by scaled Taylor series.
    # The single-edge generator has norm <=1 and the coin generator norm pi.
    scores=batch(w[:LOCAL],ix,s,4,1)[:,0].astype('d')
    a=w[LOCAL:].reshape(ROWS,16).astype('d')
    for zi,row in enumerate(ix):
        r=ROOT[row];token=r['token'].astype(int)
        src=[];dst=[]
        for j in range(r['n']):
            for k in range(64):
                if int(r['targets'][j])&(1<<k):
                    src.append(int(r['src'][j]));dst.append(k)
        u,v=np.array(src),np.array(dst)
        A=a[(token[u]-1)*64+u]+a[768+(token[u]-1)*13+token[v]]+a[924+v]
        A/=np.sqrt(1+A*A)
        phase=(v%8-u%8)+1j*(v//8-u//8)
        d=phase[:,None]/np.abs(phase[:,None])
        def residual(x,idx):
            mean=np.bincount(idx,minlength=64).clip(1)
            B=np.zeros((64,16),complex);np.add.at(B,idx,x)
            return x-(B/mean[:,None])[idx]
        def deriv(p,q):
            return (-s*A*d.conj()*q+1j*branch*math.pi*residual(p,u), A*d*p+1j*branch*math.pi*residual(q,v))
        p,q=np.ones(A.shape,complex),np.zeros(A.shape,complex)
        for outer in range(6):
            t,h=p.copy(),q.copy()
            for m in range(1,27):
                t,h=deriv(t,h)
                t*=.5/m;h*=.5/m;p+=t;q+=h
        norm=(np.abs(p)**2+np.abs(q)**2).mean(0)
        I=np.zeros((64,16));np.add.at(I,v,np.abs(q)**2/norm)
        scores[zi]+=(a[988+token]*I/(1+I)).sum()
    return scores
def run(job):
    s,seed,branch=job
    name=tag(s,16,seed,4)
    w=np.load(PC/(name+'.npy'))
    out={};ix=SPLIT['test'];y=y_from(ix)
    for n in [3,4,6,12,24,48]:
        if n<=6:
            u=ix;yy=y
        else:
            u=ix[:4096];yy=y[:4096]
        pred=predict(w,u,s,n,branch)
        bce=bces(pred,yy)
        res=dict(n=len(u),bce=bce.mean(),first4096=bce[:4096].mean())
        if n==3:
            initial=bce
            assert abs(bce.mean()-json.loads((E/'eval'/(name+'.json')).read_text())['worker']['bce'][2])<1e-7
        if n==4:
            res['delta']=(bce-initial).mean();res['se']=se(bce-initial,ID[2000:])
            child=predict(w,np.arange(len(CHILD)),s,n,branch,data=CHILD)
            res['move']=movehit(child)[2000:].mean()
        out[n]=res
    if seed==SEEDS[0]:
        sub=ix[:32]
        endpoint=exact(w,sub,s,branch)
        out['endpoint']=dict(bce=bces(endpoint,y[:32]).mean(),
               rms={n:np.sqrt(np.mean((predict(w,sub,s,n,branch)-endpoint)**2)) for n in [3,4,8,16,32,64,128,256]})
    print(name,branch,*[round(out[n]['bce'],6) for n in (3,4,6)],out[4]['move'],flush=True)
    return name+'_'+str(branch),out
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:
        res=dict(pool.map(run,[(s,seed,b) for seed in SEEDS[:4] for s in (1,-1) for b in [1,-1]]))
    (E/'span.json').write_text(json.dumps(res,indent=1)+'\n')

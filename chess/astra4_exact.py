"""Exact propagation of the finite, zero-padded Round 3 generator. Scalar initial conditions.
Input and adjoint are packed by native functions. NumPy BLAS handles the exponential action.
"""
from astra4_eval import *
from astra4_prep import H
from functools import lru_cache
import ctypes as ct
AE=E/'exact';AE.mkdir(exist_ok=True)
lib=ct.CDLL(str(D/'astra4_exact.so'))
lib.encode_source.argtypes=[vp,vp,ci,ci,vp,vp,vp,vp]
lib.encode_source.restype=None
lib.detector.argtypes=[vp,vp,ci,ci,ci,vp,vp,vp,vp,vp,vp]
lib.detector.restype=ct.c_double
lib.reverse_source.argtypes=[vp,vp,ci,ci,vp,vp,vp,vp,vp]
lib.reverse_source.restype=None
STEPS=(1,2,3,4,5,6,8,12,16)
def exact_matrix():
    from loopnet2 import SIGS,clifford_left_mult,DIRS,LoopNet2
    import torch
    torch.set_num_threads(1)
    X=np.zeros((64,64));Y=X.copy()
    for i in range(64):
        for dx,dy in DIRS:
            x,y=i%8+dx,i//8+dy
            if 0<=x<8 and 0<=y<8:
                X[i,8*y+x]=dx/(dx**2+dy**2)
                Y[i,8*y+x]=dy/(dx**2+dy**2)
    meta={}
    for key,sg in [('mink_t-',1),('eucl+',-1)]:
        L=clifford_left_mult(SIGS[key]).numpy().astype('d')
        K=np.kron(L[1]@L[2],X)+np.kron(L[1]@L[4],Y)
        assert np.array_equal(-sg*K.T,K)
        # Cross-check against exactly the old convolution on an arbitrary full state.
        rng=np.random.default_rng(4172);v=rng.standard_normal((8,64))
        old=LoopNet2('dirac:'+key,C=1).double();old.M.data.fill_(1.)
        y=old.step_field(torch.from_numpy(v.reshape(1,8,1,8,8)))
        yy=y.detach().numpy().reshape(512)
        delta=abs(yy-K@v.ravel()).max();assert delta<1e-6
        lam,P=np.linalg.eigh(1j*K if sg==1 else K)
        radius=np.max(abs(lam)); dt=.5/radius
        ev=lam*(-1j if sg==1 else 1.)
        exp=lambda n:(P*np.exp(ev*n*dt))@P.T.conj()
        T=exp(1);err=0.;imag=0.;odd=0.;norm=0.
        active=np.concatenate([np.arange(64)+i*64 for i in [0,3,5,6]])
        for n in STEPS:
            U=(P*np.exp(ev*n*dt))@P[:64,:].T.conj()
            imag=max(imag,np.max(abs(U.imag)))
            odd=max(odd,np.max(abs(np.delete(U,active,0))))
            if sg==1:norm=max(norm,np.max(abs(U.T.conj()@U-np.eye(64))))
            if n in [3,4]:err=max(err,np.max(abs(np.linalg.matrix_power(T,n)[:,:64]-U)))
            np.save(D/f'exact_{sg}_{n}.npy',np.ascontiguousarray(U[active].real,'f'))
        assert max(imag,odd,norm,err)<1e-9
        meta[key]=dict(step=dt,radius=radius,conv_max=delta,semigroup=err,imag=imag,odd=odd,isometry=norm if sg==1 else None)
    return meta
@lru_cache(None)
def op(s,n):
    return np.load(D/f'exact_{s}_{n}.npy') if s else None
def apply(w,ix,s,n,data=ROOT,grad=False):
    ix=np.ascontiguousarray(ix,'i');N=len(ix);C=(len(w)-LOCAL)//999
    assert C in (8,16,32) and len(w)==LOCAL+999*C and w.dtype=='f'
    X=np.empty((N,64,C),'f');aux=np.empty((N,64,2),'f');z=np.empty(N,'f')
    lib.encode_source(ptr(data),ptr(ix),N,C,ptr(w),ptr(X),ptr(aux),ptr(z))
    K=op(s,n)
    fields=K@X if s else X.copy()
    dw=np.empty_like(w) if grad else None
    err=np.zeros(1,'f')
    loss=lib.detector(ptr(data),ptr(ix),N,C,4 if s else 1,ptr(w),ptr(X),ptr(fields),ptr(z),ptr(dw),ptr(err))
    assert err[0]<2.e-6 and np.isfinite(loss)
    if not grad:return z,float(err[0])
    v=K.T@fields if s else fields
    lib.reverse_source(ptr(data),ptr(ix),N,C,ptr(X),ptr(v),ptr(aux),ptr(z),ptr(dw))
    return loss,dw
def initial(seed,C):
    w=init(seed,C)[:LOCAL+999*C].copy()
    rng=np.random.default_rng(seed);a=w[LOCAL:].reshape(999,C)
    a[:]=rng.standard_normal((999,32))[:,:C]*.16
    a[986:]*=.12/math.sqrt(C)
    return w
def test():
    meta=exact_matrix()
    runs=[]
    for s in (1,-1,0):
        w=initial(37,16);ix=np.arange(41)
        rng=np.random.default_rng(71)
        score,g=apply(w,ix,s,3,grad=True)
        def loss(v):
            z,_=apply(v,ix,s,3)
            return bces(z,y_from(ix)).mean()
        assert abs(loss(w)-score)<1e-8
        errors=[]
        for left,right in [(0,LOCAL),(LOCAL,LOCAL+986*16),(LOCAL+986*16,len(w))]:
            for _ in range(4):
                v=np.zeros_like(w);v[left:right]=rng.standard_normal(right-left)*.15
                h=.008
                errors.append(abs((loss(w+h*v)-loss(w-h*v))/(2*h)-float(g@v)))
        t=time.process_time()
        for _ in range(100):apply(w,np.arange(512),s,3,grad=True)
        ct=(time.process_time()-t)*18.63
        print(s,'max grad',max(errors),'estimated train CPU',ct,flush=True)
        assert max(errors)<1.e-4
        runs.append(dict(s=s,max_grad=max(errors),cpu=ct))
    meta['checks']=runs
    (E/'exact_check.json').write_text(json.dumps(meta,indent=2)+'\n')
def infer(w,s,data,ix,n):
    out=[];err=0.
    for low in range(0,len(ix),512):
        z,e=apply(w,ix[low:low+512],s,n,data=data);out.append(z);err=max(e,err)
    return np.concatenate(out),err
def run(job):
    s,seed=job
    name=f'fixed_{s}_{seed}'
    if (AE/(name+'.json')).exists():return
    w=initial(seed,16);m=np.zeros_like(w);v=np.zeros_like(w)
    rng=np.random.default_rng(seed+110)
    train=SPLIT['train'];bs=512;steps=len(train)//bs*3
    i=0;start=time.perf_counter();cpu=time.process_time()
    for epoch in range(3):
        for ids in rng.permutation(train)[:len(train)//bs*bs].reshape(-1,bs):
            loss,g=apply(w,ids,s,3,grad=True)
            i+=1;f=i/steps
            rate=.006*(.12+.88*min(1,f/.06))*(.05+.95*math.cos(max(0,f-.06)/.94*math.pi/2)**2)
            m*=.9;m+=.1*g;v*=.999;v+=.001*g*g
            scale=rate*np.sqrt(1-.999**i)/(1-.9**i)
            update=m/(np.sqrt(v)+1e-8*np.sqrt(1-.999**i))
            update[:LOCAL]*=.45
            w-=scale*update
    out=dict(seed=seed,s=s,wall=time.perf_counter()-start,cpu=time.process_time()-cpu,params=len(w),n=i,err=0.)
    np.save(AE/(name+'.npy'),w)
    cache={}
    for n in (STEPS if s else [3,4]):
        z,e=infer(w,s,ROOT,I,n);out['err']=max(e,out['err'])
        bc=bces(z,Y);row=out[n]=dict(bce=bc[2000:].mean(),legacy=bc[:2000].mean())
        if n in (3,4):
            pred,_=infer(w,s,CHILD,np.arange(len(CHILD)),n)
            hit=movehit(pred)[:,0];row.update(move=hit[2000:].mean(),old_move=hit[:2000].mean())
            cache['bce'+str(n)]=bc[2000:];cache['move'+str(n)]=hit[2000:]
    np.savez(D/(name+'.npz'),**cache)
    (AE/(name+'.json')).write_text(json.dumps(out,indent=2)+'\n')
    print(name,out['cpu'],out[3],out[4],out['err'],flush=True)
def summary():
    from astra4_pairs import compare
    res={};allz={}
    for s in (1,-1,0):
        names=[f'fixed_{s}_{k}'for k in SEEDS[:4]]
        d=[json.loads((AE/(u+'.json')).read_text())for u in names]
        allz[s]=[dict(np.load(D/(u+'.npz')))for u in names]
        avg=lambda a:[np.mean(a),np.std(a,ddof=1)]
        row=res[s]=dict(cpu=avg([v['cpu']for v in d]),err=max(v['err']for v in d))
        for n in (STEPS if s else [3,4]):
            row[n]={k:avg([v[str(n)][k]for v in d])for k in d[0][str(n)]}
    paired=res['paired']={}
    for s,t,i,j in [(1,1,4,3),(-1,-1,4,3),(1,0,3,3),(-1,0,3,3),(1,-1,3,3)]:
        r=paired[f'{s}.{i}-{t}.{j}']={}
        for k,g in [('bce',ID[2000:]),('move',SPLIT['game'][MOV[2000:]])]:
            compare(r,np.stack([z[k+str(i)]for z in allz[s]]),np.stack([z[k+str(j)] for z in allz[t]]),k,g)
    (E/'exact_summary.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':
    if '--check'in sys.argv:test()
    else:
        with ProcessPoolExecutor(int(sys.argv[1])) as p:list(p.map(run,[(s,k)for k in SEEDS[:4]for s in (1,-1,0)]))
        summary()

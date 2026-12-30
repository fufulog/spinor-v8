"""Fit a stationary tied Clifford port layer and score strict held-out tests.
Run from chess/ with .venv/bin/python -B. Uses one CPU thread per experiment."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,ctypes as c,time,math,json,sys
import numpy as np
from astra4_prep import getdata,D,E
ROOT,CHILD,SPLIT=getdata()
api=c.CDLL(str(D/'astra4_port.so'))
vp=c.c_void_p;ci=c.c_int
api.batch.restype=c.c_double
api.batch.argtypes=[vp,vp,ci,vp,vp,ci,ci,ci,ci,ci,vp,vp,vp]
local_api=None
def library(coin):
    if coin!=5:return api
    global local_api
    if not local_api:
        local_api=c.CDLL(str(D/'astra4_local.so'))
        local_api.batch.restype=c.c_double
        local_api.batch.argtypes=api.batch.argtypes
    return local_api
def ptr(a):return None if a is None else a.ctypes.data
LOCAL=248
ROWS=1001
def batch(w,ix,sg,coin,loops,counts=1,train=False,data=ROOT,trace=False):
    ix=np.ascontiguousarray(ix,dtype=np.int32)
    assert w.dtype==np.float32 and w.flags.c_contiguous
    width=(len(w)-LOCAL)//ROWS
    assert width*ROWS+LOCAL==len(w) and (width==0 or sg in (1,-1))
    grad=np.empty_like(w) if train else None
    pred=None if train else np.empty((len(ix),loops),np.float32)
    err=np.zeros(loops,np.float32) if trace else None
    raw=np.zeros(loops,np.float32) if trace else None
    loss=library(coin).batch(ptr(data),ptr(ix),len(ix),ptr(w),ptr(grad),width,sg,coin,loops,counts,ptr(pred),ptr(err),ptr(raw))
    if train:return loss,grad
    return (pred,err,raw/len(ix)) if trace else pred
def init(seed,width):
    rng=np.random.default_rng(seed)
    w=np.zeros(LOCAL+ROWS*width,np.float32)
    # Common scale initialization. These are trained, including the material skip.
    w[1:7]=np.array([1,3,3,5,9,0])*.25
    w[7:13]=-w[1:7]
    a=w[LOCAL:].reshape(ROWS,width)
    # Prefix-match columns when halving the width.
    b=rng.standard_normal((ROWS,32))[:,:width]
    a[:768]=.11*b[:768]
    a[768:924]=.23*b[768:924]+.20
    a[924:988]=.04*b[924:988]
    a[988:]=.02*b[988:]/math.sqrt(width or 1)
    return w
def y_from(ix):
    cp=ROOT['cp'][ix].astype('d')
    return 1/(1+np.exp(-cp/400))
def bces(x,y):
    x=x.astype('d')
    return np.logaddexp(0,x)-x*y
def stats(w,ix,s,coin,counts,loops=4):
    x=batch(w,ix,s,coin,loops,counts)
    b=bces(x,y_from(ix)[:,None]).mean(0)
    return b.tolist()
def check():
    ix=np.arange(17)
    out=[]
    for width in [8,16,32]:
        for sg,coin in [(1,0),(-1,0),(1,1),(-1,2),(1,3),(1,4)]:
            w=init(41,width);rng=np.random.default_rng(width+sg+coin)
            w[LOCAL+(988*width):]*=6
            loss,grad=batch(w,ix,sg,coin,3,train=True)
            z,err,raw=batch(w,ix,sg,coin,16,trace=True)
            assert abs(loss-bces(z[:,2],y_from(ix)).mean())<1e-7
            adj=[]
            for a,b in [(0,LOCAL),(LOCAL,LOCAL+988*width),(LOCAL+988*width,len(w))]:
                for _ in range(3):
                    d=np.zeros_like(w);d[a:b]=rng.standard_normal(b-a)*.1
                    eps=.002 if a!=LOCAL else .007
                    def probe(w):return bces(batch(w,ix,sg,coin,3)[:,-1],y_from(ix)).mean()
                    f=(probe(w+eps*d)-probe(w-eps*d))/(2*eps)
                    g=float(grad@d)
                    adj.append([f,g,abs(f-g)])
            maxgrad=max(x[2] for x in adj)
            print(width,sg,coin,round(loss,6),float(err.max()),raw[:4],maxgrad,flush=True)
            assert err.max()<1e-5 and maxgrad<2e-4
            out.append(dict(width=width,s=sg,coin=coin,maxnorm=float(err.max()),raw=raw.tolist(),grad=adj))
    (E/'adjoint.json').write_text(json.dumps(out,indent=1)+'\n')
    for width in (0,8,16,32):
        w=init(1,width)
        t=time.process_time()
        for k in range(40):batch(w,np.arange(k*512,(k+1)*512),1,0,3,train=True)
        t=time.process_time()-t
        print('single-core',width,int(40*512/t),'examples/sec; 3 epochs',round(t*3*len(SPLIT['train'])/(40*512),1),'cpu sec')
def tag(sg,width,seed,coin=0,counts=1,sched='fixed',budget=0):
    sig={1:'m',-1:'e',0:'l'}[sg] if width else 'l'
    return f'{sig}{width}_c{coin}_a{counts}_{sched}_s{seed}'+(f'_b{budget}' if budget else '')
def train(args):
    width,sg,seed,coin,counts,sched=args.width,args.sg,args.seed,args.coin,args.counts,args.sched
    exp=tag(sg,width,seed,coin,counts,sched,args.steps)
    run=E/args.out;run.mkdir(exist_ok=True,parents=True)
    if (run/(exp+'.json')).exists():raise FileExistsError(exp)
    w=init(seed,width); optm=np.zeros_like(w);optv=np.zeros_like(w)
    rng=np.random.default_rng(seed+110); depthrng=np.random.default_rng(seed+200)
    bs=args.bs; it=SPLIT['train'];val=SPLIT['valid'][:5000]
    steps=args.steps or args.epochs*(len(it)//bs)
    start=time.perf_counter(); cpu=time.process_time()
    cpu_train=0.; wall_train=0.; curve=[]
    print(exp,'params',len(w),'steps',steps,flush=True)
    seen=0
    for step in range(steps):
        if step%(len(it)//bs)==0:
            order=rng.permutation(it)[:(len(it)//bs)*bs].reshape(-1,bs)
        if step==0 or step%args.logevery==0:
            curve.append([step,cpu_train,wall_train,*stats(w,val,sg,coin,counts,3)])
            print(exp,*[round(x,7) for x in curve[-1]],flush=True)
        ix=order[step%len(order)]
        n=3 if sched=='fixed' else int(depthrng.integers(1,4)) if sched=='mixed' else min(3,1+int(3*step/steps))
        q=time.process_time();t=time.perf_counter()
        loss,g=batch(w,ix,sg,coin,n,counts,True)
        if not np.isfinite(loss):raise FloatingPointError(exp)
        # Adam, cosine schedule with a short linear warm-up. Same examples across arms.
        f=(step+1)/steps
        lr=args.lr*(.12+.88*min(1,f/.06))*(.05+.95*math.cos(max(0,f-.06)/.94*math.pi/2)**2)
        optm*=.9;optm+=.1*g
        optv*=.999;optv+=.001*g*g
        scale=lr*np.sqrt(1-.999**(step+1))/(1-.9**(step+1))
        update=optm/(np.sqrt(optv)+1e-8*np.sqrt(1-.999**(step+1)))
        update[:LOCAL]*=.45
        update[LOCAL+988*width:]*=1./math.sqrt(width/8 or 1)
        w-=scale*update
        cpu_train+=time.process_time()-q;wall_train+=time.perf_counter()-t
        seen+=len(ix)
    curve.append([steps,cpu_train,wall_train,*stats(w,val,sg,coin,counts,3)])
    info=dict(tag=exp,args=vars(args),curve=curve,params=len(w)-(78 if not counts else 0),
              examples=seen,train_cpu=cpu_train,train_wall=wall_train,
              total_cpu=time.process_time()-cpu,total_wall=time.perf_counter()-start)
    info['valid']=stats(w,SPLIT['valid'],sg,coin,counts,4)
    print(exp,'done',info['valid'],round(cpu_train,2),flush=True)
    np.save(run/(exp+'.npy'),w)
    (run/(exp+'.json')).write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    for name,default in dict(width=16,sg=1,seed=11,coin=0,counts=1,steps=0,epochs=3,bs=512,logevery=100).items():
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--lr',type=float,default=.006)
    p.add_argument('--out',default='port')
    p.add_argument('--sched',choices=['mixed','fixed','progressive'],default='fixed')
    args=p.parse_args()
    if args.check:check()
    else:train(args)

"""Stationary alternative to the tree. Conflict edges join opposed witnesses.
This test uses placement boundary activities as odds and the same reciprocal response as chess."""
from astra4_eval import *
from astra4_prep import H
import v3_transfer as v3
def legacy(w,h,k,stream,goal):
    line=np.array(list(v3.masks(w,h,k)),dtype=np.uint64)
    cover=(line[:,None]&line[None,:])!=0
    occ=[];targets=[];quiet=[];offset=[];end=[]
    for u,v,opts,y in stream:
        if min(y)==max(y):continue
        offset.append(len(occ));qu=True
        for op,value in zip(opts,y):
            a=v;b=u|op;occ.append((a,b));targets.append(value==max(y))
            terminal=bool(np.any((line&b)==line))
            end.append(goal if terminal else 0)
            if terminal or (a|b).bit_count()==w*h:qu=False
        quiet.append(qu)
    a,b=np.array(occ,dtype=np.uint64).T;offset=np.array(offset);n=np.diff(np.r_[offset,len(a)])
    blank=np.bitwise_count(line[None,:]&~(a|b)[:,None]).astype('d')
    c0=(line[None,:]&b[:,None])==0;c1=(line[None,:]&a[:,None])==0
    prior=1/(2.**np.maximum(1,blank)-1)
    # At an unblocked pair's intersection every shared cell is empty.
    A=cover.astype('d')
    def rival(y):
        return np.stack((y[1]@A,y[0]@A))
    def summary(scores):
        x=-goal*scores
        x[np.array(end)!=0]=np.array(end)[np.array(end)!=0]*1e6
        best=np.maximum.reduceat(x,offset)
        tied=np.abs(x-np.repeat(best,n))<1.e-10
        p=np.add.reduceat(tied*np.asarray(targets),offset)/np.add.reduceat(tied,offset)
        return dict(all=p.mean(),quiet=p[quiet].mean()),p
    out=dict(n=len(offset),quiet=sum(quiet)); p0=np.stack([prior*c0,prior*c1])
    out['terminal0'],_=summary(np.zeros(len(a)))
    U=p0;save={}
    for it in range(400):
        V=p0/(1+rival(U))
        residual=np.max(abs(V-U))
        if it in (0,1,2,3,4,5,8,16) or residual<1e-13:
            f=np.log1p(U).sum(2)
            out[str(it)],save[it]=summary(f[0]-f[1])
        if residual<1.e-13:break
        U=V
    assert residual<1.e-13
    out['limit']=out[str(it)];out['iterations']=it;out['maxdelta']=residual
    out['improve34']=int(sum(save[4]>save[3]));out['worse34']=int(sum(save[4]<save[3]))
    out['limit_vs_0']=[int(sum(save[it]>save[0])),int(sum(save[it]<save[0]))]
    return out
def mobius():
    # Any path through a branching network is a composition of d+w/x once its side loads are known.
    rng=np.random.default_rng(7193)
    def lift(t,x,y):return np.array([[t+x,y],[y,t-x]])
    def coords(A):return np.array([np.trace(A)/2,(A[0,0]-A[1,1])/2,A[0,1]])
    metric=np.diag([1.,-1.,-1.])
    err1=err2=err3=0.
    for i in range(2000):
        d1,d2,w1,w2,x=np.exp(rng.normal(0,.6,5))
        def P(d,w):return np.array([[d,w],[1.,0.]])/np.sqrt(w)
        A=P(d2,w2)@P(d1,w1)
        null=np.outer([x,1],[x,1])
        z=A@null@A.T;q=d2+w2/(d1+w1/x)
        err1=max(err1,abs(z[0,1]/z[1,1]-q))
        L=np.stack([coords(A@lift(*u)@A.T) for u in np.eye(3)],axis=1)
        err2=max(err2,np.max(abs(L.T@metric@L-metric)))
        # The real log of a positive determinant-one 2x2 hyperbolic matrix.
        chi=np.arccosh(np.trace(A)/2)
        K=chi*(A-np.eye(2)*np.cosh(chi))/np.sinh(chi)
        err3=max(err3,np.max(abs(K@K-chi**2*np.eye(2))))
    seq=[1.]
    for _ in range(8):seq.append(1+1/seq[-1])
    assert max(err1,err2,err3)<1.e-9
    return dict(n=2000,ratio=err1,metric=err2,generator=err3,uniform=seq)
if __name__=='__main__':
    out={'boost':mobius()}
    for name,w,h,k,x,r in [('ordinary',3,3,3,v3.triples(1),1),('misere',3,3,3,v3.triples(-1),-1),('c4',7,6,4,v3.c4(),1)]:
        o=legacy(w,h,k,x,r);out[name]=o
        print(name,o,flush=True)
    (E/'equilibrium.json').write_text(json.dumps(out,indent=2)+'\n')

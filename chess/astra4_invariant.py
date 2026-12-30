"""Check a stationary branching junction, split real Clifford decomposition, and exact quotient.
All matrix solves are small independent tests. The production recursion does not build dense matrices."""
from astra4_admit import *
from loopnet2 import clifford_left_mult
def spin():
    # Cl(2,1) convention time first. The pseudoscalar is +1 or -1 on each ideal.
    eye=np.eye(2);A=np.diag([1.,-1.]);B=np.array([[0.,1.],[1.,0.]]);T=A@B
    def rep(sector):
        e0=sector*T;e1=-e0@A;e2=-e0@B
        gam=[e0,e1,e2]
        blocks=[np.linalg.multi_dot([eye]+[g for i,g in enumerate(gam) if j&(1<<i)]+[eye]) for j in range(8)]
        return np.array(blocks)
    P=rep(1);M=rep(-1)
    L=clifford_left_mult((-1,1,1)).numpy()
    err=0
    for r in [P,M]:
        err=max(err,abs(np.einsum('abc,bde->acde',L,r)-np.einsum('aij,bjk->abik',r,r)).max())
    assert err==0
    assert np.all(P[[0,3,5,6]]==M[[0,3,5,6]])
    transform=np.c_[P.reshape(8,4),M.reshape(8,4)]
    assert np.linalg.matrix_rank(transform)==8
    return dict(error=float(err),pseudoscalars=[P[7,0,0],M[7,0,0]],rank=int(np.linalg.matrix_rank(transform)))
def ell(q):
    # Adjugate on 2 by 2 blocks
    return np.trace(q,axis1=-2,axis2=-1)[...,None,None]*np.eye(2)-q
def rotor(rng,shape):
    a=rng.normal(size=shape);b=rng.normal(size=shape);s=rng.normal(0,.4,shape)
    def R(t):
        c=np.cos(t);sn=np.sin(t)
        return np.stack([np.stack([c,-sn],-1),np.stack([sn,c],-1)],-2)
    return (R(a)*np.stack([np.exp(s),np.exp(-s)],-1)[...,None,:])@R(b)
def scattering():
    rng=np.random.default_rng(9875)
    max_sc=max_q=max_sens=0.;conduct=0.;eg=None
    for _ in range(1000):
        n=int(rng.integers(2,20));kids=[[] for i in range(n)]
        for i in range(1,n):kids[rng.integers(i)].append(i)
        load=np.exp(rng.normal(0,1.1,n))
        load[[i for i,k in enumerate(kids) if k and rng.random()<.6]]=0
        ww=np.exp(rng.normal(0,.6,n))
        Q=rotor(rng,(n,))*np.sqrt(ww)[:,None,None]
        # Assemble one simultaneous scattering problem in incoming and outgoing variables.
        j0=np.cumsum([0]+[len(v)+1 for v in kids]);N=j0[-1]
        S=np.zeros((N,N));link=np.zeros_like(S)
        for i,cc in enumerate(kids):
            a=j0[i];b=j0[i+1];w=np.r_[1.,ww[cc]]
            S[a:b,a:b]=2*w[None,:]/(w.sum()+load[i])-np.eye(b-a)
            for k,t in enumerate(cc):
                link[j0[t],a+k+1]=1
                link[a+k+1,j0[t]]=-1
        incoming=np.linalg.solve(np.eye(N)-link@S,np.eye(N)[0])
        outgoing=S@incoming
        equivalent=(incoming[0]-outgoing[0])/(incoming[0]+outgoing[0])
        # Unreduced block elimination. K(parent,child)=Q, K(child,parent)=-adj(Q).
        K=np.kron(np.diag(load),np.eye(2))
        X=np.copy(load)
        for i in reversed(range(n)):
            for j in kids[i]:
                X[i]+=ww[j]/X[j]
                K[2*i:2*i+2,2*j:2*j+2]=Q[j]
                K[2*j:2*j+2,2*i:2*i+2]=-ell(Q[j])
        pivot=K[:2,:2]-K[:2,2:]@np.linalg.solve(K[2:,2:],K[2:,:2])
        max_sc=max(max_sc,abs(equivalent/X[0]-1))
        max_q=max(max_q,float(np.max(abs(pivot/X[0]-np.eye(2)))))
        # Sensitivity of log load at the root to log leaf loads is a product of branch shares.
        h=np.zeros(n);h[0]=1
        for i in range(n):
            for j in kids[i]:h[j]=-h[i]*ww[j]/(X[i]*X[j])
        max_sens=max(max_sens,abs((abs(h)*load/X).sum()-1))
        conduct=max(conduct,float(X[0]))
    assert max(max_sc,max_q,max_sens)<1e-10
    # Same determinant, anisotropic load. A single invariant no longer suffices.
    q=np.diag([2.,.5]);R=np.diag([1.,2.])
    A=np.array([[0.,1.],[-1.,0.]])
    same=[(u@np.linalg.inv(R)@ell(u)).tolist() for u in [q,q@A]]
    # Boost/velocity identity r = -tanh(log X / 2), branch exchange changes its sign.
    return dict(samples=1000,full_scatter=float(max_sc),full_block=max_q,sensitivity=float(max_sens),anisotropic=same)
def trained():
    rng=np.random.default_rng(517)
    out={}
    for r in [1,2]:
        for seed in SEEDS:
            key=f'role{r}_s{seed}'
            theta=np.load(AC/(key+'.npy'));t=np.exp(theta)
            a=np.sqrt(t)[:,None,None]*rotor(rng,t.shape)
            U,S,V=np.linalg.svd(a)
            projected=S.prod(1)
            assert np.all(np.linalg.det(a)>0)
            rel=abs(projected/t-1).max()
            check=a@ell(a)/t[:,None,None]
            active=theta!=0
            vals=[]
            for k in [3,4,32]:
                vals.append(float(np.max(abs(calc(theta,I[:2048],k)-calc(np.log(projected),I[:2048],k)))))
            out[key]=dict(det_error=float(rel),branch_identity=float(np.max(abs(check-np.eye(2)))),logit_nat=vals,
                active=int(active.sum()),det_quantiles=np.quantile(t[active],[0,.1,.5,.9,1]).tolist())
    assert max(max(o['logit_nat']) for o in out.values())<1.e-10
    return out
def wave_axes():
    """Common real doublets for both generators. This is a basis identity, not a learned compression."""
    out={};I=np.eye(8)
    for name,sq in [('M',(-1,1,1)),('E',(1,1,1))]:
        l=clifford_left_mult(sq).numpy().astype('d');A=l[1]@l[2];B=l[1]@l[4]
        if name=='M':
            val,V=np.linalg.eigh(A)
            P=V[:,val>0]
            U=np.column_stack([c for u in P.T for c in (u,B@u)])
            a=np.diag([1.,-1.]);b=np.array([[0.,1.],[1.,0.]])
        else:
            cols=[]
            for x in I:
                if not cols or np.linalg.norm(np.array(cols)@x)<1.e-10:
                    cols.extend([x,A@x,B@x,A@B@x])
            U=np.column_stack(cols);a=U[:,:4].T@A@U[:,:4];b=U[:,:4].T@B@U[:,:4]
        n=len(a);R=np.eye(8//n)
        err=max(abs(U.T@U-I).max(),abs(U.T@A@U-np.kron(R,a)).max(),abs(U.T@B@U-np.kron(R,b)).max())
        out[name]=dict(dim=n,copies=8//n,error=float(err),largest_min_axis_resid=float(np.linalg.svd(A@B-B@A,compute_uv=False).min()))
        assert err<1e-13
    return out
if __name__=='__main__':
    result=dict(split=spin(),tree=scattering(),axes=wave_axes(),trained=trained())
    (E/'invariant.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['split'],result['tree'],result['axes'])
    for k in ['det_error','branch_identity','logit_nat']:
        print(k,max(np.array(v[k]).max() for v in result['trained'].values()))

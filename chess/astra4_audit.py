"""Independent checks with explicit Cl(p,q) left products, float64 PyTorch and autograd."""
from astra4_train import *
import torch
from loopnet2 import clifford_left_mult,SIGS
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
def algebra():
    out={}
    I=torch.eye(8)
    for label,squares in SIGS.items():
        L=clifford_left_mult(squares).double()
        s=-squares[0]*squares[1]
        x,y=L[1]@L[2],L[1]@L[4]
        f=torch.stack([I[0],s*x@y@I[0]],1)
        g=torch.stack([x@I[0],y@I[0]],1)
        assert torch.equal(x.T,s*x) and torch.equal(y.T,s*y)
        assert (x@x==s*I).all() and (x@y==-y@x).all()
        # oriented Clifford on a directed edge, first-order split operator
        test=[]
        for phi in [0,.1,.5,1.1,1.89,2.72,3.14,4.4,5.2]:
            u=math.cos(phi);v=math.sin(phi)
            a=u*x+v*y
            rot=torch.tensor([[u,-v],[v,u]])
            assert torch.allclose(a@f,g@rot) and torch.allclose(a@g,s*f@rot.T)
            J=torch.kron(torch.tensor([[0.,-1.],[1.,0.]]),a)
            B=torch.block_diag(f,g)
            t=.31
            P=torch.linalg.solve(torch.eye(16)-t*J,torch.eye(16)+t*J)
            K=torch.cat([torch.cat([I[:2,:2]*(1-s*t*t),-2*t*s*rot.T],1),
                         torch.cat([2*t*rot,I[:2,:2]*(1-s*t*t)],1)],0)/(1+s*t*t)
            err=(P@B-B@K).abs().max().item()
            test.append(err)
            assert err<1.e-14
        out[label]=dict(sigma=s,full_vs_reduced=max(test),
                trace_product=int(torch.trace(x@y)),commutator_rank=int(torch.linalg.matrix_rank(x@y-y@x)),
                time_real_axes=int((torch.linalg.eigvals(L[1]).imag.abs()<1e-10).sum()),
                relative_real_axes=int((torch.linalg.eigvals(x).imag.abs()<1e-10).sum()),
                edge_sv=torch.linalg.svdvals(P)[[0,-1]].tolist())
    return out
def reference(weight,record,s,coin,loops,counts=True):
    # Construct graph in Python and use complex128 despite real-vector AVX implementation.
    a=weight[LOCAL:].reshape(ROWS,-1)
    f=[0];src=[];dst=[];tok=record['token'].astype('i')
    for i in range(record['n']):
        r=int(record['src'][i]);p=int(tok[r]-1)
        f.extend([1+p,13+p*12+r//8,13+p*12+8+min(r%8,7-r%8)])
        for j in range(64):
            if int(record['targets'][i])&(1<<j):src.append(r);dst.append(j)
    u=np.array(src);v=np.array(dst)
    f.extend(157+j for j in range(4) if int(record['rights'])&(1<<j))
    if record['ep']<64:f.append(161+int(record['ep'])%8)
    if record['check']:f.append(169)
    if counts:
        for owner in (0,1):
            for site,m in enumerate(np.bincount(v[(tok[u]>6)==owner],minlength=64)):
                f+=list((170+6*tok[site]+3*owner)+np.arange(min(3,m)))
    x=a[(tok[u]-1)*64+u]+a[768+13*(tok[u]-1)+tok[v]]+a[924+v]
    # independent trig/hyperbolic expression
    t=.5*x/torch.sqrt(1+x*x)
    if s==1:
        angle=2*torch.atan(t);sn=torch.sin(angle);cs=torch.cos(angle)
    else:
        angle=2*torch.atanh(t);sn=torch.sinh(angle);cs=torch.cosh(angle)
    d=(v%8-u%8)+1j*(v//8-u//8)
    d=torch.tensor(d/np.abs(d))[:,None] if coin!=3 else torch.tensor(1+0j)
    idx=torch.as_tensor(np.r_[u,v+64*(coin==4)])
    nsites=128 if coin==4 else 64
    P=torch.nn.functional.one_hot(idx,nsites).double()
    A=((P/P.sum(0).clamp_min(1))@P.T).to(torch.cdouble)
    state=torch.cat([torch.ones_like(t),torch.zeros_like(t)]).to(torch.cdouble)
    out=[]
    for k in range(loops):
        p,q=state.chunk(2)
        h=torch.cat([cs*p-s*sn*d.conj()*q,cs*q+sn*d*p])
        h=h*math.sqrt(len(src))/torch.linalg.vector_norm(h,dim=0)
        illum=torch.nn.functional.one_hot(torch.tensor(v),64).T.double()@(h[len(src):].abs()**2)
        out.append(weight[f].sum()+(a[988+tok]*illum/(1+illum)).sum())
        if coin==1:state=h
        else:state=A@h+(-1 if coin!=2 else 1j)*(h-A@h)
    return torch.stack(out)
def checks():
    out={'algebra':algebra(),'parity':[]}
    ix=np.r_[0,1,14,np.flatnonzero(ROOT['ep']<64)[0],np.flatnonzero(ROOT['rights']==15)[0]]
    for coin in range(5):
        for s in (1,-1):
            x=init(23,16);x[:LOCAL]+=np.random.default_rng(99).normal(0,.01,LOCAL)
            w=torch.tensor(x,dtype=torch.float64,requires_grad=True)
            z=torch.stack([reference(w,ROOT[i],s,coin,4) for i in ix])
            loss=torch.nn.functional.binary_cross_entropy_with_logits(z[:,2],torch.tensor(y_from(ix)))
            loss.backward()
            pred,err,raw=batch(x,ix,s,coin,16,trace=True)
            b,g=batch(x,ix,s,coin,3,train=True)
            dz=float(np.abs(pred[:,:4]-z.detach().numpy()).max())
            dg=float(np.abs(w.grad.numpy()-g).max())
            assert dz<1.e-5 and dg<1.e-5
            out['parity'].append(dict(s=s,coin=coin,logit=dz,gradient=dg,loss=abs(b-loss.item()),maxnorm=float(err.max())))
    print(json.dumps(out,indent=1))
    (E/'parity.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':checks()

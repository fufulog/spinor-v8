"""Same certificate field for line-making games. Compare trace, phase, coin and zero."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import functools, math, pathlib, json, sys, collections
import v3_boundary as t
import numpy as np
H=pathlib.Path(__file__).resolve().parent
def masks(w,h,k):
    for i in range(w):
        for j in range(h):
            for dx,dy in ((1,0),(0,1),(1,1),(1,-1)):
                if 0<=i+(k-1)*dx<w and 0<=j+(k-1)*dy<h:
                    yield sum(1<<((i+p*dx)+w*(j+p*dy)) for p in range(k))
class Field:
    def __init__(self,w,h,k):
        self.n=w*h
        self.lines=list(masks(w,h,k))
        phi=np.array([[float(bool(m&(1<<i))) for i in range(self.n)] for m in self.lines])/math.sqrt(k)
        self.dyads=np.einsum('li,lj->lij',phi,phi).reshape(len(phi),-1)
    @functools.lru_cache(maxsize=20000)
    def eval(self,a,b,rule):
        n=self.n-(a|b).bit_count()
        weights=[]
        coin=0.
        for x in self.lines:
            if x&b==x:return (-rule,)*4
            k=(x&~(a|b)).bit_count()
            us=int(not(x&b)); them=int(not(x&a))
            weights.append((us*math.comb((n+1)//2,k)-them*math.comb(n//2,k))/math.comb(n,k))
            coin+=(us-them)/2**k
        phase=(2/math.pi)*np.arctan(np.linalg.eigvalsh((np.array(weights)@self.dyads).reshape(self.n,self.n))).mean()
        return (0.,rule*coin/len(self.lines),rule*math.fsum(weights)/len(self.lines),rule*phase)
    def measure(self,tests,rule):
        res=collections.defaultdict(list)
        for a,b,options,truth in tests:
            if min(truth)==max(truth):continue
            rows=np.array([self.eval(b,a|x,rule) for x in options])*-1
            optimal=np.array(truth)==max(truth)
            tied=np.abs(rows-rows.max(0))<1.e-12
            stats=tied[optimal].sum(0)/tied.sum(0)
            res['all'].append(stats)
            if all(rows[:,0]==0):res['quiet'].append(stats)
        return {k:dict(n=len(z),**dict(zip(('zero','coin','trace','phase'),np.mean(z,0)))) for k,z in res.items()}
def c4():
    for line in open(H.parent/'c4/labels.txt'):
        moves,*truth=line.split()
        h=[0]*7
        a=b=0
        for c in moves:
            i=int(c)-1
            a,b=b,a|(1<<(i+7*h[i]))
            h[i]+=1
        assert all((h[i]==6)==(int(x)==-1000) for i,x in enumerate(truth))
        yield a,b,[1<<(i+7*h[i]) for i in range(7) if h[i]<6],[int(np.sign(int(x))) for x in truth if int(x)!=-1000]
def triples(r):
    boards=set()
    t.states(0,0,boards)
    for a,b in sorted(boards):
        options=list(t.bits(t.FULL^(a|b)))
        yield a,b,options,[-t.value(b,a|x,r) for x in options]
if __name__=='__main__':
    f=Field(3,3,3)
    assert set(f.lines)==set(t.LINES)
    c=Field(7,6,4)
    assert len(c.lines)==69
    result=dict(ordinary=f.measure(triples(1),1),misere=f.measure(triples(-1),-1),connect4=c.measure(c4(),1))
    print(result)
    with open(sys.argv[1],'x') as out:json.dump(result,out,indent=2)

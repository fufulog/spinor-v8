"""Bounded phase counting. L=0 is the independent fair-coin leaf.
No simulation of full completions. L final equals the short product in v3_boundary.
For both signs of terminal certificates and for either mover parity."""
import cmath,functools,json,math,sys
from v3_transfer import masks,triples,c4,np
D=7
@functools.lru_cache(maxsize=None)
def moments(n):
    a=(n+1)//2
    m=1<<max(a,n-a).bit_length()  # least power of two strictly above every offset
    degrees=np.arange(0,n+1)
    initial=np.array([math.comb(n,j)/2**n for j in range(n+1)])
    phase=np.exp(2j*math.pi*(degrees-a)/m)
    amp=np.ones(n+1,dtype=complex)
    out=np.zeros((2,5,D))
    for loop in range(D):
        pi=initial*abs(amp)**2
        assert pi.sum()>=1/(n+1)-1.e-14 and np.max(abs(amp))<=1.+1.e-12
        pi/=pi.sum()
        for k in range(min(4,n)+1):
            for c,r in enumerate((a,n-a)):
                probs=np.array([math.comb(j if c==0 else n-j,k)/math.comb(n,k) for j in range(n+1)])
                out[c,k,loop]=float(pi@probs)
                if 2**loop>=m:assert abs(out[c,k,loop]-math.comb(r,k)/math.comb(n,k))<1.e-12
        amp=amp*((1+phase)/2)
        phase=phase*phase
    return out
def test(w,h,k,tests,rule):
    lines=list(masks(w,h,k))
    @functools.lru_cache(maxsize=None)
    def eval_leaf(a,b):
        n=w*h-(a|b).bit_count()
        counts=np.zeros((2,5))
        for mask in lines:
            if mask&b==mask:return np.full(D,-rule)
            needed=(mask&~(a|b)).bit_count()
            counts[0,needed]+=int(not(mask&b))
            counts[1,needed]-=int(not(mask&a))
        return rule*np.einsum('ij,ijk->k',counts,moments(n))/len(lines)
    all_rows=[];quiet=[]
    for a,b,moves,truth in tests:
        if min(truth)==max(truth):continue
        arr=-np.array([eval_leaf(b,a|x) for x in moves])
        winners=(np.array(truth)==max(truth))
        tops=abs(arr-arr.max(0))<1.e-12
        row=tops[winners].sum(0)/tops.sum(0)
        all_rows.append(row)
        if abs(arr).max()<1.:quiet.append(row)
    def report(rows):
        rows=np.array(rows)
        d=rows[:,4]-rows[:,3]
        return dict(count=len(rows),mean=np.mean(rows,axis=0).tolist(),improved=int((d>1.e-12).sum()),
                    worse=int((d< -1.e-12).sum()),tied=int((abs(d)<=1.e-12).sum()))
    return dict(all=report(all_rows),quiet=report(quiet))
def main():
    for n in range(65):moments(n)
    res=dict(ordinary=test(3,3,3,triples(1),1),misere=test(3,3,3,triples(-1),-1),connect4=test(7,6,4,c4(),1))
    before=json.load(open(sys.argv[1]))
    for key in res:
        for group in res[key]:
            row=res[key][group]
            ref=before[key][group]
            assert abs(row['mean'][0]-ref['coin'])<1.e-10
            assert abs(row['mean'][-1]-ref['trace'])<1.e-10
            print(key,group,row)
    with open(sys.argv[2],'x') as out:json.dump(res,out,indent=2)
if __name__=='__main__':main()

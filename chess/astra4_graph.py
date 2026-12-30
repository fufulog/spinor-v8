"""Labeled transfer without any game features in the score. Uniform residual ties."""
from astra4_eval import *
from astra4_prep import H
import v3_transfer as v3
import subprocess,io
from concurrent.futures import ThreadPoolExecutor
def solve(j):
    name,n,lines=j
    a=subprocess.run([D/'astra4_graph',str(n),name],input=''.join(lines),text=True,stdout=subprocess.PIPE,check=True)
    return a.stdout
def ttt(r):
    for a,b,opt,truth in v3.triples(r):
        assert opt==sorted(opt)
        yield ' '.join(map(str,[a,b,r]+truth))+'\n'
def compute(name,n,lines,jobs):
    chunks=[lines[i::jobs] for i in range(jobs)]
    with ThreadPoolExecutor(jobs) as p:out=''.join(p.map(solve,[(name,n,c) for c in chunks]))
    x=np.loadtxt(io.StringIO(out))
    assert np.isfinite(x).all()
    if name=='chess':x=x[np.argsort(x[:,0])]
    np.savez_compressed(E/(name+'_graph.npz'),x=x)
    stats={}
    for sk,mask in [('all',np.ones(len(x),bool)),('quiet',x[:,1]>0)]:
        r=x[mask,3:].reshape(-1,n,4,2)
        avg=r[:,:,:,0].mean(0)
        uniq=(r[:,:,:,1]==1).mean(0)
        stats[sk]=dict(n=len(r),hits=avg.tolist(),unique=uniq.tolist())
        if n>=4:
            d=r[:,3,:,0]-r[:,2,:,0]
            if name=='chess':ids=SPLIT['game'][x[mask,0].astype(int)]
            else:ids=np.arange(len(r))
            stats[sk]['d4_d3']=[dict(delta=m.mean(),se=se(m,ids)) for m in d.T]
        print(name,sk,len(r),avg.round(6).tolist(),flush=True)
    if name.startswith('ttt'):assert np.allclose(stats['all']['hits'][-1][:3],1)
    return stats
if __name__=='__main__':
    jobs=int(sys.argv[1]) if len(sys.argv)>1 else 6
    summary={'rules':['hard','leading','jet','finite4']}
    for r,s in [(1,'ttt'),(-1,'ttt_misere')]:summary[s]=compute(s,9,list(ttt(r)),jobs)
    summary['c4']=compute('c4',7,(H.parent/'c4/labels.txt').read_text().splitlines(keepends=True),jobs)
    fen=(H/'data.txt').read_text().splitlines(keepends=True)
    summary['chess']=compute('chess',4,[f'{i} '+fen[i] for i in MOV],jobs)
    x=np.load(E/'chess_graph.npz')['x'];assert np.array_equal(x[:,0].astype('i'),MOV)
    summary['chess']['by_split']={key:z[:,3:].reshape(-1,4,4,2)[:,:,:,0].mean(0).tolist() for key,z in [('legacy',x[:2000]),('worker',x[2000:])]}
    (E/'transfer.json').write_text(json.dumps(summary,indent=2)+'\n')

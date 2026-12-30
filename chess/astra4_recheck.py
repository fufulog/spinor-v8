"""Check the weighted bridge against direct calculation, with FEN orientation and full ties."""
from astra4_admit import *
from astra4_prep import H
import subprocess
def check():
    results={}
    fen=[s.split(';')[0] for s in (H/'fens.txt').read_text().splitlines()[:256]]
    for n,seed in [(3,11),(4,23),(32,43),(4,101)]:
        env=os.environ.copy()
        name=f'role2_s{seed}'
        env.update(ASTRA4_REPLIES=str(n),ASTRA4_TABLES='2',ASTRA4_WEIGHTS=str(D/(name+'.dat')))
        out=subprocess.check_output([D/'astra4_weighted_bridge'],env=env,
           input='isready\n'+''.join(f'position fen {f}\neval\n' for f in fen)+'quit\n',text=True)
        z=np.array([float(l.split()[-1]) for l in out.splitlines() if 'V4 learned' in l])
        assert len(z)==len(fen)
        t=np.load(AC/(name+'.npy'))
        delta=float(abs(z-calc(t,np.arange(len(fen)),n)/SCALE).max())
        print(n,seed,delta)
        assert delta<1e-11
        results[name]=dict(error=delta,loops=n,n=len(fen))
    (E/'bridge_check.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':check()

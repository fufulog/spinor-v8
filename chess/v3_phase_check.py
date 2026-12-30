"""Independent real symmetric spectral calculation. Verify the C++ phase and invariants."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import contextlib,sys,random,json,pathlib
import numpy as np
import chess
from v3_play import Depth,HERE
def direct(b):
    a=np.zeros((64,64))
    for x in chess.scan_forward(b.occupied):
        c=b.color_at(x)
        for y in chess.scan_forward(b.attacks_mask(x)&~b.occupied_co[c]):
            path=[x,y,*chess.scan_forward(chess.between(x,y))]
            a[np.ix_(path,path)]+=(1 if c==b.turn else -1)/len(path)
    return a
def raw(h):
    return 2/np.pi*np.arctan(np.linalg.eigvalsh(h)).sum()
def test(folder):
    rng=random.Random(0)
    n=sign=match=eligible=agreement=0
    peak=err=color=unit=rep=0.
    independent=0
    with contextlib.closing(Depth(folder)) as player:
        for line in open(HERE/'fens.txt'):
            fen,cp,truth=line.strip().split(';')
            b=chess.Board(fen)
            mv=list(b.legal_moves)
            terms,scores=player.query(b,5,1)
            h=direct(b)
            expected=raw(h)
            err=max(err,abs(terms[0]-expected))
            peak=max(peak,abs(expected)/64)
            if abs(int(cp))>50:
                eligible+=1
                sign+=(round(terms[0],10)>0)==(int(cp)>0)
            if abs(h.trace())>.5:
                independent+=1
                agreement+=int((h.trace()>0)==(expected>0))
            choice=max((round(scores[m.uci()],10),rng.random(),m.uci()) for m in mv)[2]
            rng.choice(mv)
            match+=choice==truth
            if n%20==0:
                other=b.copy(stack=False)
                other.turn=not other.turn
                color=max(color,abs(expected+raw(direct(other))),abs(expected-raw(direct(b.mirror()))))
                eye=np.eye(64)
                u=np.linalg.solve(eye+1j*h,eye-1j*h)
                unit=max(unit,np.linalg.norm(u.conj().T@u-eye,2))
                p=np.linalg.matrix_power(u,64)
                rep=max(rep,np.linalg.norm(p.conj().T@p-eye,2))
            n+=1
    assert err<1.e-10 and color<1.e-10 and unit<1.e-10 and rep<1.e-10 and peak<1
    return dict(n=n,eligible=eligible,sign=sign,match=match,peak=peak,error_raw=err,
                symmetric_raw=color,unitary=unit,unitary64=rep,agreement=agreement,unequal_counts=independent)
if __name__=='__main__':
    out=test(pathlib.Path(sys.argv[1]).resolve())
    print(out,flush=True)
    with open(sys.argv[2],'x') as f: json.dump(out,f,indent=2)

"""Export positive edge masses and check FEN inference against the trained array path."""
from astra4_admit import *
from astra4_prep import H
import subprocess
def export():
    sample=(H/'fens.txt').read_text().splitlines()[:200]
    query=''.join(f"{n} 0 "+x.split(';')[0]+';\n' for n in (3,4) for x in sample)
    maxerr=0
    for role in (1,2):
        for seed in SEEDS:
            name=f'role{role}_s{seed}'
            theta=np.load(AC/(name+'.npy'))
            dst=D/(name+'.dat')
            np.exp(theta).astype('<f8').tofile(dst)
            r=subprocess.run([D/'astra4_weighted',str(role),dst],text=True,input=query,stdout=subprocess.PIPE,check=True)
            y=np.fromstring(r.stdout,sep=' ')
            ref=np.concatenate([calc(theta,np.arange(len(sample)),n)/SCALE for n in (3,4)])
            maxerr=max(maxerr,abs(y-ref).max())
    assert maxerr<1e-10
    print('max trained forward error',maxerr)
    (E/'weight_export.json').write_text(json.dumps(dict(positions=len(sample),comparisons=len(sample)*2*2*len(SEEDS),error=maxerr))+'\n')
if __name__=='__main__':export()

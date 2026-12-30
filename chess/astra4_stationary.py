from astra4_eval import *
import subprocess
def f(data):
    q=subprocess.run([D/'astra4_stationary'],input=data.tobytes(),capture_output=True,check=True)
    z=np.frombuffer(q.stdout,dtype='d').reshape(-1,9)
    assert len(z)==len(data)
    return z,float(q.stderr.decode().split()[-1])
z,err=f(ROOT[I]);c,errc=f(CHILD)
hit=movehit(c)
out={'residual':max(err,errc)}
for name,sl in [('worker',slice(2000,None)),('legacy',slice(0,2000))]:
    cp=ROOT['cp'][I[sl]]
    mask=abs(cp)>50
    out[name]={'bce':bces(z[sl]/4,Y[sl,None]).mean(0).tolist(),
               'sign':((z[sl][mask]>0)==(cp[mask,None]>0)).mean(0).tolist(),
               'move':hit[sl].mean(0).tolist(), 'quiet':hit[sl][QUIET[sl]].mean(0).tolist(),
               'error_to_fixed':abs(z[sl]-z[sl,-1:]).mean(0).tolist()}
print(out['residual'],out['worker'])
(E/'stationary.json').write_text(json.dumps(out,indent=2)+'\n')

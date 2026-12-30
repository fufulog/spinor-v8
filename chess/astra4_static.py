"""Score unweighted chess response on same worker-held-out roots and legal children."""
from astra4_eval import *
from astra4_prep import H
import subprocess,time
KEYS=['material','astra3leaf','h16','h17']+[str(i) for i in range(30,45)]+[f'{mode}.{n}' for n in [1,2,3,4,5,6,8] for mode in (31,32)]+['31.frozen']
def collect():
    t=time.monotonic()
    fen=(H/'data.txt').read_text().splitlines()
    need=set(MOV); sel=''.join(f'{i} {int(i in need)} '+fen[i].split(';')[0]+'\n' for i in I)
    dst=D/'response.txt'
    with dst.open('w') as f:subprocess.run([D/'astra4_static'],stdout=f,text=True,input=sel,check=True)
    with (D/'moves.tsv').open() as test, dst.open() as source:
        j=0
        for line in source:
            a,m,_=line.split(' ',2)
            if m=='-':
                assert int(a)==I[j];j+=1
            else:assert test.readline().split()[:2]==[a,m]
        assert j==len(I) and not test.readline()
    raw=np.loadtxt(dst,usecols=range(2,len(KEYS)+2))
    group=np.zeros(len(I),int);group[np.searchsorted(I,MOV)]=SIZE
    parent=np.cumsum(np.r_[0,1+group[:-1]])
    assert len(raw)==len(I)+len(CHILD)
    z=raw[parent];child=np.delete(raw,parent,0)
    np.savez(D/'response.npz',z=z,child=child)
    dst.unlink()
    print('static time',time.monotonic()-t,flush=True)
def summarize():
    cache=np.load(D/'response.npz');z=cache['z'];child=cache['child']
    b=bces(z/4,Y[:,None])
    cp=ROOT['cp'][I];valid=np.abs(cp)>50
    sign=(np.round(z,10)>0)==(cp[:,None]>0)
    hit=movehit(child);rawhit=movehit(child,False)
    # Impedance measured in bits, scored as a Boltzmann move likelihood with no fitted temperature.
    l=-child*math.log(2)*1.75
    l[M[:,3]==0]=0.
    l-=np.repeat(np.maximum.reduceat(l,BEG,axis=0),SIZE,axis=0)
    nll=np.log(np.add.reduceat(np.exp(l),BEG,axis=0))-l[M[:,1]==1]
    filt=(SIZE>1)&(np.minimum.reduceat(M[:,3],BEG)!=-1)
    out={}
    for key,r,mv in [('worker',np.arange(len(I))>=2000,np.arange(len(MOV))>=2000),('legacy',np.arange(len(I))<2000,np.arange(len(MOV))<2000)]:
        dest=out[key]={}
        for k,label in enumerate(KEYS):
            dest[label]=dict(bce=float(b[r,k].mean()),sign=float(sign[r&valid,k].mean()),move=float(hit[mv,k].mean()),
                    mateonly=float(rawhit[mv,k].mean()),quiet=float(hit[mv&QUIET,k].mean()),nll=float(nll[mv&filt,k].mean()))
        dest['data']=dict(rows=int(r.sum()),eligible=int(sum(r&valid)),moves=int(mv.sum()),quiet=int(sum(mv&QUIET)),free=int(sum(mv&filt)))
        dest['paired']={}
        for name1,name2 in [('31','h16'),('31','astra3leaf'),('31','34'),('31','31.frozen'),('31','35'),('31','30'),('31.4','31.3'),('31','31.4'),('32.4','32.3')]:
            i,j=KEYS.index(name1),KEYS.index(name2)
            delta=dest['paired'][name1+'-'+name2]={}
            for tag,arr,ids,mask in [('bce',b,ID,r),('sign',sign*1.,ID,r&valid),('move',hit,SPLIT['game'][MOV],mv),('nll',nll,SPLIT['game'][MOV],mv&filt)]:
                u=arr[mask,i]-arr[mask,j]
                delta[tag]=dict(diff=float(u.mean()),se=se(u,ids[mask]))
        if key=='worker':
            for k in KEYS:print(k,*[round(t,6) for t in dest[k].values()])
            print('paired',dest['paired']['31.4-31.3'])
    (E/'response_static.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    if '--report' not in sys.argv:collect()
    summarize()

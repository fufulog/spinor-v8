"""Undo the actual generation shuffle so entire workers can be held out."""
import json,random,pathlib,subprocess,hashlib
import numpy as np
H=pathlib.Path(__file__).resolve().parent
D=H/'astra4_cache'
E=H/'astra4_evidence'
DT=np.dtype([('targets','<u8',(32,)),('token','u1',(64,)),('src','u1',(32,)),('n','u1'),('rights','u1'),('ep','u1'),('clock','u1'),('cp','<i2'),('term','i1'),('check','u1')])
assert DT.itemsize==360
def getdata(d=D):
    return np.memmap(d/'root.dat',DT,'r'),np.memmap(d/'children.dat',DT,'r'),dict(np.load(d/'split.npz'))
def main():
    E.mkdir(exist_ok=True)
    lines=(H/'data.txt').read_bytes()
    assert lines.startswith((H/'fens.txt').read_bytes())
    rows=lines.decode().splitlines()
    n=len(rows); assert n==399990
    order=list(range(n));random.Random(0).shuffle(order)
    order=np.array(order); idx=np.arange(n)
    p=np.argsort(order); worker=order//(n//15)
    fields=[s.split(';')[0].split() for s in rows]
    ply=np.array([(int(f[5])-1)*2+(f[1]=='b') for f in fields])
    game=np.cumsum(np.r_[True,(np.diff(ply[p])<=0)|(np.diff(worker[p])!=0)])[order]
    # Guard exact board duplicates across workers as well. Include rights and EP.
    keys=[' '.join(f[:4]) for f in fields]
    held=set(x for i,x in enumerate(keys) if worker[i]>=12 or i<2000)
    train=np.flatnonzero((worker<12)&(idx>=2000)&np.array([s not in held for s in keys]))
    val=np.flatnonzero((worker==12)&(idx>=2000))
    test=np.flatnonzero((worker>=13)&(idx>=2000))
    main=np.arange(2000)
    rng=np.random.default_rng(4141)
    move=np.sort(np.r_[main,rng.choice(test,4000,replace=False)])
    make=np.zeros(n,np.int8);make[move]=1
    report=dict(sha256=hashlib.sha256(lines).hexdigest(),train=len(train),valid=len(val),test=len(test),original=len(main),
                dropped_duplicates=int(((worker<12)&(idx>=2000)).sum()-len(train)),clusters=int(len(set(game[test]))),
                workers=np.bincount(worker).tolist(),moves=len(move))
    np.savez(D/'split.npz',train=train,valid=val,test=test,original=main,worker=worker,game=game,move=move,ply=ply)
    with subprocess.Popen([D/'astra4_data',D],stdin=subprocess.PIPE,text=True) as p:
        for i,s in enumerate(rows):p.stdin.write(f'{i} {make[i]} {s}\n')
        p.stdin.close()
        assert p.wait()==0
    root,children,_=getdata()
    assert np.array_equal(root['cp'],np.load(H/'data.npz')['y'])
    import chess
    x=np.load(H/'X2.npy',mmap_mode='r')
    for i in np.r_[rng.choice(idx,1000,replace=False),np.flatnonzero(root['ep']<64)[:100]]:
        a=root[i];t=a['token']
        y=np.zeros((64,14),np.uint8)
        for j in range(a['n']):
            s=a['src'][j];y[s,t[s]-1]=1
            for dst in chess.scan_forward(int(a['targets'][j])): y[dst,12+int(t[s]>6)]+=1
        assert np.array_equal(y,x[i].reshape(64,14))
    report.update(children=len(children),ep=int((root['ep']<64).sum()))
    print(report)
    (E/'split.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()

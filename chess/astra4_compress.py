"""D2: rotate trained channels, truncate, and refit under explicit rank constraints.
A full-rank continuation receives exactly the same additional examples."""
from astra4_eval import *
from concurrent.futures import ProcessPoolExecutor
CD=E/'svd';CD.mkdir(exist_ok=True)
def factors(w,rank):
    u,d,v=np.linalg.svd(w[LOCAL:].reshape(ROWS,-1).astype('d'),full_matrices=False)
    return w[:LOCAL].copy(),(u[:,:rank]*np.sqrt(d[:rank])).astype('f'),(np.sqrt(d[:rank])[:,None]*v[:rank]).astype('f'),d
def assemble(base,left,right):
    return np.concatenate([base,(left@right).ravel()])
def refit(w,sg,seed,rank):
    if rank==16:
        parts=[w.copy()]
    else:
        parts=list(factors(w,rank)[:3])
    m=[np.zeros_like(x) for x in parts]
    v=[np.zeros_like(x) for x in parts]
    train=SPLIT['train'];bs=512
    order=np.random.default_rng(20260+seed).permutation(train)[:(len(train)//bs)*bs].reshape(-1,bs)
    begin=time.process_time()
    for t,ix in enumerate(order,1):
        weights=assemble(*parts) if rank!=16 else parts[0]
        loss,g=batch(weights,ix,sg,0,3,train=True)
        if rank==16:
            grad=[g]
        else:
            b,P,Q=parts
            G=g[LOCAL:].reshape(ROWS,-1)
            grad=[g[:LOCAL],G@Q.T,P.T@G]
        lr=.002*(.05+.95*math.cos(.5*math.pi*t/len(order))**2)
        for j,(a,x,y,h) in enumerate(zip(parts,m,v,grad)):
            x*=.9;x+=.1*h;y*=.999;y+=.001*h*h
            upd=(x/(1-.9**t))/(np.sqrt(y/(1-.999**t))+1.e-8)
            if j==0:upd[:LOCAL]*=.45
            if rank==16:upd[LOCAL+988*16:]*=2**-.5
            a-=lr*upd
    return (assemble(*parts) if rank!=16 else parts[0]),parts,time.process_time()-begin
def run(job):
    sg,seed=job; name=tag(sg,16,seed)
    outfile=CD/(name+'.json')
    if outfile.exists():return
    w=np.load(PC/(name+'.npy'));out={}
    for r in [1,2,3,4,8,12,16]:
        b,P,Q,d=factors(w,r)
        rec=assemble(b,P,Q)
        x=batch(rec,I,sg,0,4)
        if r==16:assert np.max(np.abs(rec-w))<1.e-5
        err=bces(x,Y[:,None])
        out['rank'+str(r)]=dict(energy=float((d[:r]**2).sum()/(d**2).sum()),sv=d.tolist(),
                 bce=err[2000:].mean(0).tolist(),legacy=err[:2000].mean(0).tolist())
        if r==4:
            hit=movehit(batch(rec,np.arange(len(CHILD)),sg,0,4,data=CHILD))
            out['rank4']['move']=hit[2000:].mean(0).tolist()
            np.savez(D/(name+'_svd4.npz'),bc=err[2000:,2],hit=hit[2000:,2])
    for r in [4,16]:
        rec,parts,sec=refit(w,sg,seed,r)
        x=batch(rec,I,sg,0,4)
        err=bces(x,Y[:,None])
        hit=movehit(batch(rec,np.arange(len(CHILD)),sg,0,4,data=CHILD))
        out['refit'+str(r)]=dict(cpu=sec,params=sum(a.size for a in parts),bce=err[2000:].mean(0).tolist(),
                      legacy=err[:2000].mean(0).tolist(),move=hit[2000:].mean(0).tolist())
        np.savez(CD/(name+'_rank'+str(r)+'.npz'),*parts)
        np.savez(D/(name+'_refit'+str(r)+'.npz'),bc=err[2000:,2],hit=hit[2000:,2])
    outfile.write_text(json.dumps(out,indent=1)+'\n')
    print(name,*[round(k['bce'][2],6) for k in out.values()],flush=True)
def report():
    output={}
    for sg,side in [(1,'M'),(-1,'E')]:
        tags=[tag(sg,16,seed) for seed in SEEDS]
        allr=[json.loads((CD/(name+'.json')).read_text()) for name in tags]
        result={}
        for k in allr[0].keys():
            result[k]={}
            for p in allr[0][k].keys():
                values=[r[k][p] for r in allr]
                result[k][p]={'mean':np.mean(values,0).tolist(),'sd':np.std(values,0,ddof=1).tolist()}
            print(side,k,*[round(x,6) for x in result[k]['bce']['mean'][2:]],round(result[k].get('energy',dict(mean=1))['mean'],5))
        data={k:[np.load(D/(t+k+'.npz')) for t in tags] for k in ['','_svd4','_refit4','_refit16']}
        result['contrast']={}
        for left,right in [('_svd4',''),('_refit4',''),('_refit4','_refit16')]:
            for key,ids in [('bc',ID[2000:]),('hit',SPLIT['game'][MOV[2000:]])]:
                get=lambda k: np.stack([q[key] if k else q[{'bc':'bce','hit':'move'}[key]][:,0] for q in data[k]])
                dif=get(left)-get(right)
                result['contrast'][left+'-'+right+key]=dict(delta=dif.mean(),sd_seed=dif.mean(1).std(ddof=1),se_game=se(dif.mean(0),ids))
        output[side]=result
    (E/'svd_summary.json').write_text(json.dumps(output,indent=1)+'\n')
if __name__=='__main__':
    if sys.argv[1:]!=['--report']:
        with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv)>1 else 4) as p:
            list(p.map(run,[(s,k) for k in SEEDS for s in [1,-1]]))
    report()

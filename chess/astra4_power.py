"""Rule-derived normalization, a separate SF self-play stream and response ablations."""
from astra4_eval import *
from astra4_prep import H
import subprocess
NAMES=['unit','expected','octant','square','actual','star','shell','directions']
LABELS=[name+suffix for name in NAMES for suffix in ['','_centre']]+['mat','astra','h16','h17']+['expected'+str(k) for k in range(1,7)]
def generate_set(kind):
    if kind=='old':
        lines=(H/'data.txt').read_text().splitlines()
        ids=I;when=np.isin(I,MOV);gid=ID
        fen=[];cp=[];best=[]
        for i in ids:
            f,c,m=lines[i].split(';');fen.append(f);cp.append(int(c));best.append(m)
        groups={'legacy':np.arange(len(ids))<2000,'worker':np.arange(len(ids))>=2000}
    else:
        rows=[a.split('\t') for a in (E/'fresh.tsv').read_text().splitlines()]
        game,noise,fen,cp,best=zip(*rows);g=np.array(game,int)
        gid=np.unique(g,return_inverse=True)[1]
        ids=np.arange(len(fen))
        when=np.ones(len(ids),bool)
        # Use only fresh roots and children for tests. Identify possible duplicate board states.
        orig=set(' '.join(x.split()[:4]) for x in (H/'data.txt').read_text().splitlines())
        known=np.array([' '.join(x.split()[:4]) in orig for x in fen])
        assert len(gid)==len(known)
        no=np.asarray(noise,float)>0
        groups={'clean':~no&~known,'noisy':no&~known,'pooled':~known}
        print('fresh overlap',int(known.sum()),len(known),flush=True)
    dest=D/('power_'+kind+'.dat')
    if not dest.exists():
        with dest.with_suffix('.part').open('wb') as out:
            subprocess.run([D/'astra4_power'],stdout=out,check=True,text=True,
                input=''.join(f'{i} {int(k)} {f};{m}\n' for i,k,f,m in zip(ids,when,fen,best)))
        dest.with_suffix('.part').replace(dest)
    raw=np.memmap(dest,'d','r').reshape(-1,28)
    par=raw[:,1]<0
    assert np.array_equal(raw[par,0],ids)
    val=raw[par,2:]
    mv=raw[~par]
    parent=mv[:,0].astype(int)
    begin=np.flatnonzero(np.r_[True,np.diff(parent)>0]);sz=np.diff(np.r_[begin,len(mv)])
    assert np.array_equal(parent[begin],ids[when])
    flags=mv[:,1].astype(int)
    gold=(flags&1)!=0;quiet=(flags&2)!=0;draw=(flags&4)!=0;mate=(flags&8)!=0
    assert (np.add.reduceat(gold,begin)==1).all()
    ch=np.round(mv[:,2:],6);ch[draw]=0;ch[mate]=-1.e7
    peaks=np.minimum.reduceat(ch,begin,axis=0)
    tied=ch==np.repeat(peaks,sz,axis=0)
    hit=np.add.reduceat(tied*gold[:,None],begin,axis=0)/np.add.reduceat(tied,begin,axis=0)
    playable=(np.maximum.reduceat(mate,begin)==0)&(sz>1)
    logits=-math.log(2)*1.75*ch
    logits-=np.repeat(np.maximum.reduceat(logits,begin,axis=0),sz,axis=0)
    nll=np.log(np.add.reduceat(np.exp(logits),begin,axis=0))-logits[gold]
    cp=np.asarray(cp,float)
    prob=1/(1+np.exp(-cp/400))
    bce=bces(val/4,prob[:,None]);sign=((np.round(val,11)>0)==(cp[:,None]>0)).astype(float)
    summary={}
    for group,mask in groups.items():
        filt=mask[when]
        q=filt&quiet[gold]
        stats={'bce':(bce[mask],gid[mask]),'sign':(sign[mask&(abs(cp)>50)],gid[mask&(abs(cp)>50)]),
               'move':(hit[filt],gid[when][filt]),'quiet':(hit[q],gid[when][q]),
               'nll':(nll[filt&playable],gid[when][filt&playable])}
        row={'n':{k:len(v[1])for k,v in stats.items()},'games':len(np.unique(gid[mask]))}
        print(group,row,flush=True)
        for j,label in enumerate(LABELS):
            row[label]={name:z[:,j].mean() for name,(z,_) in stats.items()}
            print(label,*[round(v,6) for v in row[label].values()],flush=True)
        row['paired']={}
        for a,b in [('expected','unit'),('expected','octant'),('expected','astra'),('expected','actual'),('expected','h16'),('expected4','expected3'),('expected_centre','unit_centre')]:
            i,j=LABELS.index(a),LABELS.index(b)
            paired=row['paired'][a+'-'+b]={}
            for name,(z,groups) in stats.items():
                u=z[:,i]-z[:,j];paired[name]=dict(delta=u.mean(),se=se(u,groups))
        summary[group]=row
    return summary
if __name__=='__main__':
    result={}
    for name in ['old','fresh']:result.update(generate_set(name))
    (E/'normalization.json').write_text(json.dumps(result,indent=1)+'\n')

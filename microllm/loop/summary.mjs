// Run in microllm. Every comparison uses the same rows. All measures in bits.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const dir='runs/loop/', read=f=>fs.readFileSync(f,'utf8').trimEnd().split(/\r?\n/).slice(1).map(r=>r.split(',')),
      rows=f=>read(dir+'results/'+f+'.csv').map(r=>r.map(Number)),
      num=(a,k)=>a.reduce((m,x)=>m+x[k],0),
      sum=a=>a.reduce((m,x)=>m+x,0)
const pairs=[]
function compare(name,first,second) {
  assert(first.length && first.length===second.length)
  let seed=73171
  const random=()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return (seed>>>0)/4294967296}
  const d=first.map((a,i)=>{
    assert.equal(a[0],second[i][0]);assert.equal(a[1],second[i][1])
    return [a[1],a[3],second[i][3],a[3]-second[i][3]]
  })
  const n=num(d,0),N=d.length,b=[]
  for(let i=0;i<20000;i++){
    let m=0,s=0
    for(let j=0;j<N;j++){const x=d[Math.floor(random()*N)];m+=x[0];s+=x[3]}
    b.push(s/m)
  }
  b.sort((a,b)=>a-b)
  const values=[num(d,1)/n,num(d,2)/n,num(d,3)/n,b[500],b[19499]]
  assert(values.every(Number.isFinite))
  pairs.push([name,n,N,...values.map(x=>x.toFixed(9)),d.filter(r=>r[3]>0).length])
}
const averages=(a,s)=>rows('joint.'+a+'.'+s+'.42').map(r=>r.slice(0,4))
for(const s of ['val','test'])for(const a of ['m3','v5']) {
  const seeds=[42,43,44].map(k=>rows('joint.'+a+'.'+s+'.'+k))
  const avg=averages(a,s)
  for(let i=0;i<avg.length;i++) {
    for(const sample of seeds){
      assert.equal(sample[i][0],avg[i][0]);assert.equal(sample[i][1],avg[i][1])
    }
    for(const j of [2,3]) avg[i][j]=sum(seeds.map(x=>x[i][j]))/3
  }
  assert.equal(num(avg,1),s==='test'?3911680:3892224)
  compare(a+'_'+s,avg.map(x=>[x[0],x[1],0,x[2]]),avg)
  for(const [k,sample] of seeds.entries()) {
    const old=read('runs/written/'+s+'/'+a+'.'+(42+k)+'.full.csv')
    for(const [i,x] of sample.entries()){
      assert(+old[i][0]===x[0] && +old[i][1]===x[1] && Math.abs(x[2]-Number(old[i][3]))<1e-4)
    }
  }
}
const arms={}
for(const name of ['joint','calibration','lookup','text','info','phase','unsharp','no_transfer','fixed','frozen3','frozen4','frozen8','frozen32']) {
  const z=arms[name]=rows(name+'.m3.test.42')
  compare(name,z.map(x=>[x[0],x[1],0,x[2]]),z)
}
for(const [a,b] of [['lookup','text'],['text','joint'],['phase','joint'],['info','joint'],['unsharp','joint'],['no_transfer','joint'],['frozen3','frozen4'],['frozen3','frozen8'],['frozen8','frozen32']]) compare(a+'_'+b,arms[a],arms[b])
for(const s of ['val','test']){
  const old=read('runs/written/'+s+'/m3.42.full.csv').map(r=>r.map(Number))
  const expert=a=>read(dir+'experts/'+a+'.'+s+'.csv').map(r=>r.map(Number))
  for(const name of ['shared.routed','shared.wrong','fitted.routed','fitted.wrong'])
    compare(name+'.'+s,old,expert(name))
  compare('wrong_to_routed.'+s,expert('shared.wrong'),expert('shared.routed'))
}
const header=['comparison','bytes','files','from','to','saved','ci025','ci975','wins']
fs.writeFileSync(dir+'comparisons.csv',[header,...pairs].map(row=>row.join(',')).join('\n')+'\n')
const bench=read(dir+'live/bench.csv')
const speed=[]
for (const mode of ['parent','written','joint','exhaustive']) {
  const d=bench.filter(r=>r[1]===mode).map(x=>x.map(Number))
  assert(d.length===7 && num(d,2)===1792)
  const vals=[num(d,2)/num(d,3),...[5,6,7,8].map(i=>num(d,i)/7)]
  speed.push([mode,num(d,2),...vals.map(x=>x.toFixed(4))])
}
fs.writeFileSync(dir+'speed.csv',['mode,bytes,bytes_s,step_us,head_us,recall_us,nodes',...speed.map(x=>x.join(','))].join('\n')+'\n')
const swaps=read(dir+'live/swap.csv').map(x=>x.map(Number))
assert.equal(swaps.length,160)
for (const copies of [1,16]) {
  const a=swaps.filter(x=>x[0]===copies && x[8])
  assert(a.length===64 && a.every(x=>x[5]===x[7]))
  console.log('copies, switch, A correct, B correct, both, base',copies,a.filter(x=>x[5]!==x[6]).length,
    a.filter(x=>x[2]===x[5]).length,a.filter(x=>x[3]===x[6]).length,
    a.filter(x=>x[2]===x[5] && x[3]===x[6]).length,
    sum(a.map(x=>Number(x[2]===x[4])+Number(x[3]===x[4]))))
}
console.log('Paired comparisons',pairs.length)
const fast=read(dir+'live/fast.csv'), fastspeed=[]
for(const mode of ['parent','written','joint','exhaustive']){
  const d=fast.filter(r=>r[1]===mode).map(x=>x.map(Number))
  assert(d.length===7 && num(d,2)===1792)
  const v=[num(d,2)/num(d,3),...[5,6,7,8].map(i=>num(d,i)/7)]
  fastspeed.push([mode,num(d,2),...v.map(x=>x.toFixed(4))])
}
fs.writeFileSync(dir+'fast-speed.csv',['mode,bytes,bytes_s,step_us,head_us,recall_us,nodes',...fastspeed.map(x=>x.join(','))].join('\n')+'\n')
const blocks=['bytes,original_us,new_us,original_bytes_s,new_bytes_s,min_accepted_no_overhead,min_accepted_serial_readout']
for(let t=1;t<=256;t*=2) {
  const [old,now]=['blocks','fastblocks'].map(k=>{
    const d=read(dir+'live/'+k+'.csv').map(x=>x.map(Number)).filter(x=>x[1]===t)
    assert(d.length===5)
    return 1e6*num(d,3)/num(d,2)
  })
  blocks.push([t,old.toFixed(2),now.toFixed(2),(1e6*t/old).toFixed(1),(1e6*t/now).toFixed(1),
    Math.ceil(now/100),Math.ceil(now/(100-Number(fastspeed[2][4])))].join(','))
}
fs.writeFileSync(dir+'blocks.csv',blocks.join('\n')+'\n')
const comp=read(dir+'live/completion.csv')
assert.equal(comp.length,462)
const pg=['arm,files,matched_bytes,mean_prefix,exact64,repeats16']
for(const a of ['written','joint']){
  const ns=comp.filter(x=>x[2]===a).map(x=>x.map(Number))
  assert.equal(ns.length,231)
  pg.push([a,ns.length,num(ns,3),(num(ns,3)/ns.length).toFixed(4),ns.filter(x=>x[3]===64).length,num(ns,5)].join(','))
}
const signs=[0,0,0]
for(let i=0;i<comp.length;i+=2){
  const a=comp[i],b=comp[i+1]
  assert(a[0]===b[0] && a[1]===b[1] && a[2]==='written' && b[2]==='joint')
  signs[Math.sign(+b[3]-a[3])+1]++
}
console.log('prefix shorter, tied, longer',signs)
fs.writeFileSync(dir+'continuations.csv',pg.join('\n')+'\n')
const code=['arm,seed,draws,checked,passed,tasks_with_pass,greedy_checked,greedy_passed']
for(const a of ['written','joint']){
  const g=read(dir+'live/'+a+'.grade.csv')
  assert.equal(g.length,432)
  for(const seed of ['42','43','44','all']){
    const rows=g.filter(x=>x[1]===seed||seed==='all'),greedy=rows.filter(x=>x[2]==='0')
    const tot=(r,j)=>sum(r.map(x=>Number(x[j])))
    if(seed!=='all' && a==='written'){
      const old=read('runs/written/code/'+(seed==='42'?'':'seed'+seed+'/')+'full.csv').filter(r=>r[1]==='daughter')
      assert.deepEqual(old.map(r=>[r[0],seed,...r.slice(2)]),rows)
    }
    code.push([a,seed,rows.length,tot(rows,3),tot(rows,4),new Set(rows.filter(x=>+x[4]).map(x=>x[0])).size,
               tot(greedy,3),tot(greedy,4)].join(','))
  }
}
fs.writeFileSync(dir+'grading.csv',code.join('\n')+'\n')

// Usage: node v6/report.mjs val PREFIX REF MODEL=path.csv MODEL=path.csv ...
// Every contrast is paired on exact file/window keys. Resample files, preserving each
// file's window count. This quantifies file variation conditional on fitted weights.
import {readFileSync as read, writeFileSync as write} from 'node:fs';
import {strict as assert} from 'node:assert';
const [split,dest,ref,...inputs]=process.argv.slice(2);
assert(['val','test'].includes(split) && inputs.length);
const csv=(f,header)=>{
 const [names,...rows]=read(f,'utf8').trimEnd().split('\n');
 assert.equal(names,header);
 return rows.map(line=>line.split(','));
};
const flags=new Map(csv('runs/v6/corpus/flags_1500_0.csv','split,file,flagged,observed')
 .filter(r=>r[0]===split).map(r=>[+r[1],+r[2]]));
const all=new Map();
for(const file of inputs) {
 const [name,path]=file.split('=');
 const prefix=new Map();
 for(const [id,index,route,bytes,bits,f16,l256,correct] of csv(path,'file,window,route,bytes,bits,first16,last256,top_hit')) {
  assert(flags.has(+id));assert(+bytes===1024 && Number.isFinite(+bits) && +bits>0);
  let key=name+'.'+route,k=id+'/'+index;
  if(route==='native')prefix.set(k,+f16);
  if(route!=='online16' && route!=='muted')assert(Math.abs(prefix.get(k)-f16)<2e-3, 'noncausal or misaligned first chunk');
  if(!all.has(key))all.set(key,new Map());
  let rows=all.get(key);assert(!rows.has(k));
  rows.set(k,{id:+id,n:+bytes,bits:+bits,first:+f16,tail:+l256,correct:+correct});
 }
}
let table='split,filter,route,files,bytes,bpb,tail256_bpb,top_hit,ref,saved,lo95,hi95,files_better\n';
const baseline=all.get(ref);assert(baseline,ref);
for(const clean of [false,true]) {
 for(const [route,rows] of all) {
  const files=new Map();
  assert.equal(rows.size,baseline.size);let n=0,sum=0,tail=0,hits=0,gain=0;
  for(const [key,r] of rows){
   const orig=baseline.get(key);assert(orig && r.n===orig.n);
   if(clean && flags.get(r.id))continue;
   const x=files.get(r.id)??[0,0];
   x[0]+=r.n;x[1]+=orig.bits-r.bits;files.set(r.id,x);
   sum+=r.bits;n+=r.n;tail+=r.tail;hits+=r.correct;gain+=orig.bits-r.bits;
  }
  const d=[...files.values()],L=d.length;
  assert(L>0);
  let state=0x672b9980;
  const resamples=new Float64Array(20000);
  if(ref!==route) for(let b=0;b<resamples.length;b++){
   let a=0,c=0;
   for(let j=0;j<L;j++){
    state^=state<<13;state^=state>>>17;state^=state<<5;
    const x=d[Math.floor((state>>>0)*L/4294967296)];
    a+=x[0];c+=x[1];
   }
   resamples[b]=c/a;
  }
  resamples.sort();
  const f=x=>x.toFixed(8);
  table+=[split,clean?'screened':'all',route,L,n,f(sum/n),f(tail*4/n),f(hits/n),ref,
    f(gain/n),f(resamples[499]),f(resamples[19499]),d.filter(x=>x[1]>0).length].join(',')+'\n';
 }
}
write(dest,table); console.log(table.trim());

// Usage: node v6/measure.mjs FILE.csv   -> .summary.csv and stdout.
import {readFileSync as read,writeFileSync as write} from 'node:fs';
import {strict as check} from 'node:assert';
const dest=process.argv[2];
check(dest.endsWith('.csv'));
const [header,...lines]=read(dest,'utf8').trim().split('\n');
const cols=header.split(',');
const rows=lines.map(line=>{
 const fields=line.split(',');
 check.equal(fields.length,cols.length);
 return Object.fromEntries(fields.map((x,i)=>{
  if(cols[i]==='mode')return ['mode',x];
  check(x.length && Number.isFinite(+x));return [cols[i],+x];
 }));
});
const unique=key=>Array.from(new Set(rows.map(x=>x[key])));
const sum=(r,k)=>r.reduce((s,x)=>s+(k?x[k]:x),0);
const f=x=>x.toFixed(8);
let table='';
if(cols[0]==='rep'){
 const n=unique('file').length,reps=unique('rep');
 check(rows.every(x=>x.mismatch===0 && x.sec>0 && x.calls<=x.bytes && x.verified>=x.bytes));
 table='mode,policy,files,bytes_per_rep,runs,min_Bps,median_Bps,max_Bps,us_per_byte,mean_A,verified_per_call,repairs_per_call,repeated4_fraction,unique_bytes_mean,mismatches\n';
 const names=unique('mode');
 for(const key of names) {
  const mode=rows.filter(x=>x.mode===key);
  const rates=reps.map(k=>{
   const v=mode.filter(x=>x.rep===k);
   check.equal(new Set(v.map(x=>x.file)).size,n);check.equal(v.length,n);
   return sum(v,'bytes')/sum(v,'sec');
  }).sort((a,b)=>a-b);
  const med=(rates[Math.floor(rates.length/2)]+rates[(rates.length-1)>>1])/2;
  const bytes=sum(mode,'bytes'),calls=sum(mode,'calls');
  table+=[key,mode[0].policy,n,bytes/reps.length,reps.length,...[rates[0],med,rates.at(-1),1e6/med,bytes/calls,sum(mode,'verified')/calls,sum(mode,'repairs')/calls,sum(mode,'rep4')/(bytes-4*mode.length),sum(mode,'unique')/mode.length].map(f),sum(mode,'mismatch')].join(',')+'\n';
 }
}else{
 check.equal(cols[0],'file');
 const files=unique('file'),n=files.length;
 const datum=new Map(rows.map(x=>[x.file+'/'+x.mode,x]));
 check.equal(datum.size,n*6);check.equal(datum.size,rows.length);
 check(rows.every(x=>x.n===2048 && x.bits>0 && (x.mode.startsWith('same')?x.file===x.source:x.file!==x.source)));
 table='mode,ref,files,n,bpb,first256,last256,accuracy,gain,lo95,hi95,better\n';
 for(const [mode,ref] of [['mute','mute'],['live','mute'],['same','mute'],['foreign','mute'],['same','foreign'],['same_live','live'],['foreign_live','live'],['same_live','foreign_live']]){
  const a=files.map(i=>datum.get(i+'/'+mode)),b=files.map(i=>datum.get(i+'/'+ref));
  const delta=a.map((x,i)=>(b[i].bits-x.bits)/x.n);
  const boot=new Float64Array(20000);
  let state=0x672b9980;
  for(let j=0;j<boot.length;j++){
   let g=0;
   for(let i=0;i<n;i++){
    state^=state<<13;state^=state>>>17;state^=state<<5;
    g+=delta[Math.floor((state>>>0)*n/4294967296)];
   }
   boot[j]=g/n;
  }
  boot.sort();
  const N=sum(a,'n');
  table+=[mode,ref,n,N,...[sum(a,'bits')/N,sum(a,'first256')/(n*256),sum(a,'last256')/(n*256),sum(a,'hit')/N,sum(delta)/n,boot[499],boot[19499]].map(f),delta.filter(x=>x>0).length].join(',')+'\n';
 }
}
write(dest.slice(0,-4)+'.summary.csv',table);console.log(table.trim());

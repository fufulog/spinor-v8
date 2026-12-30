const fs=require('fs')
for(const ext of ['machine.h','machine.c','score.c']) {
 let s=fs.readFileSync('written/'+ext,'utf8').replaceAll('WFound','CStat').replace('"source.h"','"corpus.h"')
 if(ext==='machine.c') {
  s=s.replace('const CStat *found;','const CStat *found;\n    unsigned full;').replace('q->found=(w->flags&W_SOURCE)?source:NULL;', 'q->found=(w->flags&W_SOURCE)?source:NULL;\n    q->full=0;')
  s=s.replace('Read q;lookup(w,m,source,&q);','Read q;lookup(w,m,source,&q);q.full=1;')
  const a=s.indexOf('    if (q->found && q->found->len'),b=s.indexOf('    unsigned mode=(w->flags&W_SYMBOL)')
  s=s.slice(0,a)+fs.readFileSync('runs/written/dev/wavefeatures','utf8')+s.slice(b)
  s=s.replace('h.version==3','h.version==4').replace('3,digest(w)','4,digest(w)')
 }
 if(ext==='score.c') {
   s=s.replace('src+(d->first+j)*SCORED+i','src+8*((d->first+j)*SCORED+i)').replace('SCORED*sizeof(CStat)','SCORED*8*sizeof(CStat)').replaceAll('found->len[0]','found->longest')
 }
 fs.writeFileSync('written/'+ext,s)
}

const fs=require('fs')
function write(name,fn) {
 const file='written/'+name; fs.writeFileSync(file,fn(fs.readFileSync(file,'utf8')))
}
write('machine.h',s=>s.replace('W_PARENT=128, W_ALL=255','W_PARENT=128, W_ALL=255, W_FIXED=256'))
write('machine.c',s=>s.replace('q->found=(w->flags&W_SOURCE)?', 'q->found=(w->flags&(W_SOURCE|W_FIXED))?')
 .replace('    unsigned half=128u>>k,start=', '    if (w->flags==W_FIXED) {\n        const CStat *f=q->found+(q->full?node:k);\n        // Fixed log opinion pool. Three parts Daughter to one part\n        // training-source backoff. No fit or online weight updates.\n        return f->x[21] || f->x[0] ? .25*(f->x[0]/16.-base) : 0.;\n    }\n    unsigned half=128u>>k,start=')
 .replace('if (rate>0) for','if (rate>0 && w->flags!=W_FIXED) for')
 .replace('fmax(1e-280,exp((double)logits[c]-peak))','exp(fmax((double)logits[c]-peak,-600.))')
 .replace('w->flags>W_ALL','w->flags>W_FIXED'))
write('score.c',s=>s.replace('number(argv[4],W_ALL)','number(argv[4],W_FIXED)')
 .replace('else if (flags&W_SOURCE)','else if (flags&(W_SOURCE|W_FIXED))')
 .replace('        for (size_t i=0;i<count;i++) rows[i]=score_file(init,m,data.data,in,parent,docs+i,rate,src);',
  fs.readFileSync('runs/written/dev/avg_impl','utf8')))

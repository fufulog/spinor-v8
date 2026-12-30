const fs=require("fs")
function update(path,pairs) {
 let s=fs.readFileSync(path,'utf8')
 for(const [a,b] of pairs){if(!s.includes(a))throw new Error(a); s=s.replace(a,b)}
 fs.writeFileSync(path,s)
}
update('written/machine.h',[
 ['#include <stdint.h>', '#include <stdint.h>\n#include "source.h"'],
 ['W_SCOPE=32, W_ALL=63','W_SCOPE=32, W_LOCAL=63, W_SOURCE=64, W_ALL=127'],
 ['W_WIDTH=80','W_WIDTH=112'],
 ['WMemory *m, const float path','WMemory *m, const WFound *source, const float path'],
 ['const WMemory *m, const double prior','const WMemory *m, const WFound *source, const double prior']
])
update('written/machine.c',[
 ['uint32_t tag[W_BANKS];','const WFound *found;\n    uint32_t tag[W_BANKS];'],
 ['const WMemory *m,Read *q) {','const WMemory *m,const WFound *source,Read *q) {\n    q->found=(w->flags&W_SOURCE)?source:NULL;'],
 ['    unsigned mode=(w->flags&W_SYMBOL)?', fs.readFileSync('runs/written/dev/features','utf8').trimEnd()],
 ['WMemory *m,const float path','WMemory *m,const WFound *source,const float path'],
 ['const WMemory *m,const double prior','const WMemory *m,const WFound *source,const double prior'],
 ['lookup(w,m,&q);','lookup(w,m,source,&q);'],['lookup(w,m,&q);','lookup(w,m,source,&q);'],
 ['2,digest(w)','3,digest(w)'],['h.version==2','h.version==3']
])
update('written/score.c',[
  ['double base,pred,first,rest,word,indent,other,bound,closer;', 'double base,pred,first,rest,word,indent,other,bound,closer,short_base,short_pred,long_base,long_pred;'],
  ['n_other,n_bound,n_closer;', 'n_other,n_bound,n_closer,short_n,long_n;'],
  ['const Doc *d,float lr)', 'const Doc *d,float lr,const WFound *src)'],
  ['WScore a=written_learn(w,m,row->logit[i],y,lr);',
   'const WFound *found=src?src+(d->first+j)*SCORED+i:NULL;\n            WScore a=written_learn(w,m,found,row->logit[i],y,lr);\n            if (found && found->len[0]>=64) {r.long_base+=a.base;r.long_pred+=a.predicted;r.long_n++;}\n            if (found && found->len[0]<16) {r.short_base+=a.base;r.short_pred+=a.predicted;r.short_n++;}'],
  ['if(argc!=8 ||','if((argc!=8 && argc!=9) ||'],
  ['MODEL NEW_CSV','MODEL NEW_CSV [SOURCE_HINTS]'],
  ['    WModel *init=alloc', '    Bytes hints={0};\n    if (argc==9) {\n        hints=read_bytes(argv[8]);\n        if(hints.size!=paths.size/sizeof(*in)*SCORED*sizeof(WFound)) die("hint schedule mismatch");\n    } else if (flags&W_SOURCE) die("missing source hints");\n    const WFound *src=(const WFound*)hints.data;\n    WModel *init=alloc'],
  ['docs+i,rate);','docs+i,rate,src);'],['docs+i,rate);','docs+i,rate,src);'],
  ['close_n,close_delta','close_n,close_delta,short_n,short_base,short_pred,long_n,long_base,long_pred'],
  ['%zu,%.9f\\n",','%zu,%.9f,%zu,%.9f,%.9f,%zu,%.9f,%.9f\\n",'],
  ['r.n_closer,r.closer*invln2);','r.n_closer,r.closer*invln2,r.short_n,r.short_base*invln2,r.short_pred*invln2,\n                r.long_n,r.long_base*invln2,r.long_pred*invln2);'],
  ['    free(init);','    if (hints.data) munmap((void*)hints.data,hints.size);\n    free(init);']
])

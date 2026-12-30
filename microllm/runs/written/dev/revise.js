const fs=require('fs');
function update(path,pairs) {
 let s=fs.readFileSync(path,'utf8')
 for(const [a,b] of pairs){if(!s.includes(a))throw new Error(a); s=s.replace(a,b)}
 fs.writeFileSync(path,s)
}
update('written/machine.h',[
 ["W_SHAPE=4, W_ALL=7","W_SHAPE=4, W_STACK=8, W_NAMES_LOOKUP=16, W_SCOPE=32, W_ALL=63"],
 ["W_NAMES=64, W_KEYWORDS=16","W_NAMES=64"],["W_WIDTH=80","W_WIDTH=80"],
 ["last_indent, code_indent","last_indent, line_shape"],["len, sig","len, word_shape"]
])
update('written/machine.c',[
 ['(!trusted && !bound)','!trusted'],['    uint8_t prev=(uint8_t)s->raw;\n',''],['    (void)prev;\n',''],
 ['s->prefix=s->len=0;', 's->prefix=s->len=s->word_shape=0;'],
 ['s->len++;s->prefix=join(s->prefix,c);', 's->len++;s->prefix=join(s->prefix,c);s->word_shape=join(s->word_shape,category(c));'],
 ['s->indent=s->column=0;', 's->indent=s->column=s->line_shape=0;'],
 ['s->column++;','if(!s->leading) s->line_shape=join(s->line_shape,category(c));\n        s->column++;'],
 ['tags[5]=join(low&255,ix?join(ix,s->last_indent):join(mode,s->braces));',
  'tags[5]=join(ix?join(ix,s->last_indent):s->line_shape,mode);'],
 ['tags[7]=join(low&255,join(s->depth?s->frame[s->depth-1].head:0,mode));',
  'tags[7]=join(s->len?s->prefix:low&255,join(s->depth?s->frame[s->depth-1].head:0,mode));'],
 ['tags[9]=join(p,s->word_id[0]);','tags[9]=join(s->len?p:low&0xffff,s->word_id[0]);'],
 ['tags[10]=join(join(p,s->token[0]),s->token[1]);','tags[10]=join(join(s->len?p:low&255,s->token[0]),s->token[1]);'],
 ['tags[14]=join(s->prefix,join(s->shape[0],join(s->shape[1],s->shape[2])));',
  'tags[14]=join(s->len?s->prefix:low&255,join(s->shape[0],join(s->shape[1],s->shape[2])));'],
 ['tags[15]=join(low&0xffff,join(s->shape[0],s->shape[1]));','tags[15]=join(s->word_shape,join(low&255,join(s->shape[0],s->shape[1])));'],
 ['if (w->flags&W_LAYOUT) {\n        q->close', 'if (w->flags&W_STACK) {\n        q->close'],
 ['if ((w->flags&W_SYMBOL) && written_code(s)', 'if ((w->flags&W_NAMES_LOOKUP) && written_code(s)'],
 [' || !is_visible(s,n)) continue;', ' || ((w->flags&W_SCOPE) && !is_visible(s,n))) continue;'],
 ['q->bound[q->n++]=n->bound;', 'q->bound[q->n++]=(w->flags&W_SCOPE)?n->bound:(i<12);'],
 ['if (w->flags&W_LAYOUT) {\n        // Keep', 'if (w->flags&W_STACK) {\n        // Keep'],
 ['    }\n    if (w->flags&W_SYMBOL) {\n        int a=', '    } else {\n        // Equal-width control with ordinary byte history in the same rows.\n        for(unsigned j=0;j<8;j++) x[56+j]=.5f*side((s->raw>>(8*j))&255,start,half);\n        for(unsigned j=0;j<4;j++) x[64+j]=x[j]*x[49]*.5f;\n    }\n    if (w->flags&W_NAMES_LOOKUP) {\n        int a='],
 ['    }\n    unsigned mode=', '    } else {\n        for(unsigned j=0;j<12;j++) x[68+j]=.5f*x[j+4]*x[49];\n    }\n    unsigned mode='],
 ['(s->len?1+(s->len>1)+(s->len>3):0):0;', '(s->len?1+(s->len>1)+(s->len>3):0):((s->raw>>16)&3);'],
 ['p->id[3]=513+((q->context+(mode<<3))*8+k);','unsigned ctx=w->flags&W_STACK?q->context:(s->raw>>8)&7;\n    p->id[3]=513+((ctx+(mode<<3))*8+k);'],
 ['1,digest(w)','2,digest(w)'],['h.version==1','h.version==2']
])

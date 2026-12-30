const fs=require('fs')
for(const ext of ['machine.h','machine.c','score.c','check.c']) {
 let s=fs.readFileSync('written/'+ext,'utf8')
 if(ext==='machine.h') {
  s=s.replace('W_SOURCE=64, W_ALL=127','W_SOURCE=64, W_PARENT=128, W_ALL=255').replace('W_WIDTH=112','W_WIDTH=128')
  s=s.replace('const float path[8]','const float parent[8], const float path[8]').replace('const double prior[256]','const float logits[256], const double prior[256]')
 }
 if(ext==='machine.c') {
  s=s.replace('double base,Input *p)', 'double parent,double base,Input *p)')
  s=s.replace('    unsigned mode=(w->flags&W_SYMBOL)?',fs.readFileSync('runs/written/dev/dualfeatures','utf8')+'    unsigned mode=(w->flags&W_SYMBOL)?')
  s=s.replace('const float path[8]','const float parent[8],const float path[8]').replace('node,k,path[k],','node,k,parent[k],path[k],')
  s=s.replace('const double prior[256]','const float logits[256],const double prior[256]')
  s=s.replace('    pred[1]=1.;', '    double parent[512];\n    float peak=logits[0];\n    for(unsigned j=1;j<256;j++) peak=fmaxf(peak,logits[j]);\n    for(unsigned c=0;c<256;c++) parent[256+c]=fmax(1e-280,exp((double)logits[c]-peak));\n    for(int i=255;i>0;i--) parent[i]=parent[2*i]+parent[2*i+1];\n    pred[1]=1.;')
  s=s.replace('node,k,z,&t);', 'node,k,(float)log(parent[2*node+1]/parent[2*node]),z,&t);')
  s=s.replace('h.version==4','h.version==5').replace('4,digest(w)','5,digest(w)')
 }
 if(ext==='score.c') {
  s=s.replace('const PathRow *rows,const Doc','const PathRow *rows,const PathRow *parent,const Doc')
  s=s.replace('w,m,found,row->logit[i]', 'w,m,found,parent[d->first+j].logit[i],row->logit[i]')
  s=s.replace('    Bytes hints={0};','    snprintf(name,sizeof name,"runs/daughter/paths/%s.%s.bin",argv[1],argv[2]);\n    Bytes base=read_bytes(name);\n    const PathRow *parent=(const PathRow*)base.data;\n    if(base.size!=paths.size) die("base size mismatch");\n    for(size_t j=0;j<paths.size/sizeof(*in);j++) if(in[j].file_start!=parent[j].file_start || in[j].window_start!=parent[j].window_start) die("base path alignment");\n    Bytes hints={0};')
  s=s.replaceAll('data.data,in,docs+i','data.data,in,parent,docs+i').replace('    free(init);','    munmap((void*)base.data,base.size);\n    free(init);')
 }
 if(ext==='check.c') s=s.replaceAll('m,bits,prior_path','m,bits,path,prior_path').replace('m,tree,prior,mass','m,tree,logits,prior,mass')
 fs.writeFileSync('written/'+ext,s)
}

// One self-contained, equation-only scientific page. Node 22 or newer.
// Usage: node evidence/math/v9/render.cjs [file.png]   (from project root)
// Everything is local. The source and fonts are independent of the reference PNG.
'use strict'
const {readFileSync,writeFileSync,existsSync,renameSync,mkdirSync}=require('node:fs')
const {resolve,dirname,join}=require('node:path')
const {homedir}=require('node:os')
const {execFileSync}=require('node:child_process')
const {crc32}=require('node:zlib')
const assert=require('node:assert/strict')
function local(name,version){
  const cache=join(homedir(),'.bun','install','cache',name+'@'+version+'@@@1')
  return existsSync(cache)?cache:dirname(require.resolve(name+'/package.json'))
}
const katexDir=local('katex','0.16.25'),katex=require(katexDir)


const src=readFileSync(join(__dirname,'clue.tex'),'utf8').trim()
const sections=src.split(/\n\s*\n/).map(s=>s.split('\n').map(x=>x.trim()))
assert.equal(sections.length,3)
const W=2000,H=1981,K=3
const path=resolve(process.argv[2]||join(__dirname,'../../../publish/exact-copy-memory-clue.png'))
const dist=join(katexDir,'dist')
const css=readFileSync(join(dist,'katex.min.css'),'utf8').replace(/url\(fonts\/([^)]+\.woff2)\)/g,
 (_,name)=>'url(data:font/woff2;base64,'+readFileSync(join(dist,'fonts',name)).toString('base64')+')')
// A recheck of the delivered sheet needs no renderer when the mathematical
// source, layout code, KaTeX assets and actual PNG bytes still match.
const {createHash}=require('node:crypto')
const digest=b=>createHash('sha256').update(b).digest('hex')
const standard=!process.argv[2]&&!process.env.MEASURE_ONLY&&!process.env.CHROMIUM
const stamp=join(__dirname,'page.sha256')
const key=[digest(src+'\n'),digest(readFileSync(__filename)),digest(katex.version+'\n'+css)].join('\n')+'\n'
if(standard && existsSync(stamp) && existsSync(path) &&
   readFileSync(stamp,'utf8')===key+digest(readFileSync(path))+'\n'){
  console.log('verified unchanged',path)
  process.exit(0)
}
const {chromium}=require(local('playwright-core','1.65.1'))
const {PNG}=require(local('pngjs','7.0.0'))
const rows=sections.map((block,idx)=>block.map((raw,j)=>{
  const math=katex.renderToString(raw,{displayMode:true,output:'html',trust:false,throwOnError:true,strict:'error'})
  return '<div class="row" data-block="'+idx+'" data-i="'+j+'">'+math+'</div>'
}).join('\n')).join('\n')
const markup='<!doctype html><meta charset="utf-8"><style>'+css+String.raw`
  *{box-sizing:border-box}
  body,html{margin:0;width:2000px;height:1981px;overflow:hidden;background:#faf9f5}
  .row{position:absolute;left:50%;white-space:nowrap;width:max-content;transform:translate(-50%,0);margin:0;color:#201f1d;font-kerning:normal}
  .katex-display{margin:0;white-space:nowrap}
  .katex{font-size:1em;line-height:1.2}
  .rule{position:absolute;left:62.5px;width:1875px;height:1.33px;background:#d5d4d0}
  .bottom{position:absolute;left:0;bottom:0;width:100%;height:1px;background:#737374}
</style><div class="rule" style="top:322px;height:3px;background:linear-gradient(#e6e5e1 0 1px,#dfdeda 1px 2px,#f7f6f2 2px)"></div><div class="rule" style="top:986px;height:3px;background:linear-gradient(#f6f5f1 0 1px,#d6d5d1 1px 2px,#ecebe7 2px)"></div><div class="bottom"></div>`+rows
function chunk(type,data) {
  const chunk=Buffer.alloc(data.length+12)
  chunk.writeUInt32BE(data.length)
  chunk.write(type,4,'ascii')
  data.copy(chunk,8)
  chunk.writeUInt32BE(crc32(chunk.subarray(4,-4)),chunk.length-4)
  return chunk
}
function withSource(buf) {
  // Plain math in a portable uncompressed tEXt chunk, without paths or commands.
  const tex=Buffer.from(src+'\n','utf8')
  assert(!tex.some(byte=>byte===0||byte>127),'Source must be plain ASCII TeX')
  const payload=Buffer.concat([Buffer.from('LaTeX\0','ascii'),tex])
  const tags=chunk('tEXt',payload)
  const image=Buffer.concat([buf.subarray(0,33),tags,buf.subarray(33)])
  assert.equal(image.toString('ascii',37,41),'tEXt')
  assert.deepEqual(image.subarray(47,41+image.readUInt32BE(33)),tex)
  return image
}
;(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROMIUM||'/usr/bin/chromium',headless:true,
    args:['--disable-gpu','--disable-background-networking','--disable-dev-shm-usage','--font-render-hinting=none']})
  let png,metrics
  try{
    const page=await browser.newPage({viewport:{width:W,height:H},deviceScaleFactor:K,offline:true})
    const problems=[]
    page.on('pageerror',e=>problems.push(e.message))
    page.on('console',e=>{if(e.type()==='error')problems.push(e.text())})
    await page.setContent(markup,{waitUntil:'load'})
    metrics=await page.evaluate(async()=>{
      await document.fonts.ready
      if([...document.fonts].some(f=>f.status==='error'))throw Error('missing font')
      const out=[]
      const plan=[
        [72,284,22.8,1450],
        [352,955,17.05,1420],
        [1016,1584,17.05,1420]
      ]
      for(const [i,[start,end,size,limit]] of plan.entries()){
        const list=[...document.querySelectorAll('[data-block="'+i+'"]')]
        for(const el of list)el.style.fontSize=size+'px'
        await document.fonts.ready
        const widths=list.map(el=>el.getBoundingClientRect().width)
        const dims=list.map((el,j)=>{
          const font=Math.min(size,size*limit/widths[j])
          el.style.fontSize=font+'px'
          return {font,w0:widths[j]}
        })
        const heights=list.map(el=>el.getBoundingClientRect().height)
        const gap=(end-start-heights.reduce((x,y)=>x+y,0))/(list.length-1)
        let y=start
        for(const [j,el] of list.entries()){
          el.style.top=y+'px'
          const b=el.getBoundingClientRect()
          out.push({i,j,y,bottom:b.bottom,w:b.width,h:b.height,gap,...dims[j]})
          y+=heights[j]+gap
        }
      }
      return out
    })
    for(const t of metrics)console.log(t.i+'.'+(t.j+1),[t.y,t.bottom,t.w,t.w0,t.font,t.gap].map(x=>x.toFixed(1)).join(' '))
    assert.deepEqual(problems,[])
    if(process.env.MEASURE_ONLY)return
    png=await page.screenshot({type:'png',animations:'disabled',timeout:30000})
  }finally{await browser.close()}
  if(!png)return
  // Rasterize the high-DPI typeset page once, using a low-ringing resampling filter.
  const out=execFileSync('magick',['png:-','-filter','Lanczos2','-resize',W+'x'+H+'!','-alpha','on','-strip','png32:-'],
    {input:png,maxBuffer:10<<20})
  const page=withSource(out)
  const data=PNG.sync.read(page, {checkCRC:true})
  assert.equal(data.width,W)
  assert.equal(data.height,H)
  assert.deepEqual([...data.data.subarray(0,4)],[250,249,245,255])
  // Fail before replacing a good page if an edit collided or ran past a margin.
  let last=-1
  for(const {i,j,y,bottom,gap,w,font} of metrics){
    const label='block '+(i+1)+', row '+(j+1)
    assert(gap>=5 && font>=16.9 && w<=1421, 'layout out of limits at '+label)
    let left=W,right=-1,top=H,base=-1
    for(let yy=Math.floor(y)-2;yy<=Math.ceil(bottom)+2;yy++){
      for(let x=0;x<W;x++){
        if(data.data[4*(yy*W+x)]>225)continue
        left=Math.min(left,x);right=Math.max(right,x);top=Math.min(top,yy);base=yy
      }
    }
    assert(right>left && left>=265 && right< W-265, 'empty or clipped '+label)
    assert(Math.abs(left+right+1-W)<10, 'off centre '+label)
    assert(top-last>=5, 'insufficient separation '+label)
    last=base
  }
  assert.equal(metrics.length,sections.flat().length)
  assert(data.data[4*(323*W+W/2)]<230 && data.data[4*(987*W+W/2)]<230)
  mkdirSync(dirname(path),{recursive:true})
  const tmp=path+'.tmp'
  writeFileSync(tmp,page)
  renameSync(tmp,path)
  if(standard)writeFileSync(stamp,key+digest(page)+'\n')
  console.log('wrote',path,page.length,'bytes')
})().catch(e=>{console.error(e);process.exitCode=1})

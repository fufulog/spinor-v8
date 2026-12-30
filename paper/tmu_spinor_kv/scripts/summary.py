"""A local, self-contained view of the adjudicated contrasts."""
import csv, json
from pathlib import Path
out=Path(__file__).resolve().parents[1]
def table(stem):
    with (out/'data'/(stem+'.csv')).open() as f:return list(csv.DictReader(f))
speed={(r['run'],int(r['mode'])):float(r['median']) for r in table('speed')}
quality={r['arm']:r for r in table('documents')}
rows=[['FP16, vectorized',speed['speed64_vector',0],1],['BC5, submitted',speed['speed64_point',0],2],['BC5, rescheduled',speed['speed64_texvec',0],2],['Gated pairs',speed['speed64',3],3],['Gated fours',speed['speed64',4],3],['Always pairs',speed['speed64',1],4],['Always fours',speed['speed64',2],4]]
points=[[name,float(quality[k]['tail_delta']),float(quality[k]['tail_lo']),float(quality[k]['tail_hi'])] for name,k in [('Live pairs','live2'),('Live fours','live4'),('Frozen pairs','frozen2'),('Frozen fours','frozen4'),('Shuffled pairs','shuffled2'),('Shuffled fours','shuffled4')]]
page="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spinor V8 review controls</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px/1.45 var(--font-sans,system-ui);color:var(--foreground,CanvasText)}
main{max-width:900px;margin-inline:auto}
header{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;margin:0 0 12px}
h2{font-size:16px;letter-spacing:-.015em;line-height:1.25;margin:0}
nav{display:flex;gap:4px}
button{font:inherit;font-size:12px;color:inherit;background:transparent;padding:5px 10px;border:1px solid var(--border,#888);border-radius:var(--radius,6px);cursor:pointer}
button[aria-pressed=true]{background:var(--secondary,#74747428);border-color:var(--foreground,CanvasText);font-weight:600}
.row{display:grid;grid-template-columns:146px 1fr 66px;align-items:center;column-gap:12px;height:34px}
.track{height:22px;position:relative;border-left:1px solid var(--border,#888);background-image:linear-gradient(to right,transparent calc(100% - 1px),var(--border,#8885) calc(100% - 1px));background-size:20% 100%}
.bar{position:absolute;top:4px;height:14px;border-radius:0 3px 3px 0}
.line{position:absolute;top:10px;height:2px;background:var(--chart-2,#148c8a)}
.dot{position:absolute;top:6px;width:10px;height:10px;margin-left:-5px;border-radius:50%;background:var(--chart-2,#148c8a)}
.value,.scale{font-family:var(--font-mono,monospace);font-size:12px;font-variant-numeric:tabular-nums;text-align:right}
.scale{position:relative;height:14px;opacity:.76;font-size:11px}.scale span{position:absolute;transform:translateX(-50%)}.scale span:first-child{transform:none}.scale span:last-child{transform:translateX(-100%)}
.note{font-size:12px;opacity:.82;margin:10px 0 0}
.unit{font-size:12px;opacity:.8;margin-bottom:5px}
.first{border-top:1px solid var(--border,#8885)}
@media(max-width:500px){.row{grid-template-columns:111px 1fr 54px;column-gap:6px;font-size:12px;height:37px}.value{font-size:11px}.scale{font-size:10px}h2{font-size:15px}.note{font-size:12px}.scale span:nth-child(even):not(:last-child){visibility:hidden;width:0}}
</style></head><body>
<main>
<header><h2>Spinor V8 on the RTX 5050 Laptop</h2><nav aria-label="Choose result"><button id="speed" aria-pressed="true">Decode speed</button><button id="quality" aria-pressed="false">Tail loss</button></nav></header>
<div id="content" aria-live="polite"></div>
</main>
<script>
const speed=__SPEED__, quality=__QUALITY__;
const colors=['','var(--chart-1,#3077bb)','var(--chart-2,#168785)','var(--chart-3,#c57422)','var(--chart-4,#9561ba)'];
function show(isSpeed){
 document.getElementById('speed').setAttribute('aria-pressed',String(isSpeed));
 document.getElementById('quality').setAttribute('aria-pressed',String(!isSpeed));
 let html='<div class="unit">'+(isSpeed?'64 KiB context · median bytes/s · higher is better':'Change in bits/byte, positions 4,096–8,191 · positive is worse')+'</div>';
 const list=isSpeed?speed:quality;
 list.forEach(([name,val,c,d],i)=>{
  const title=isSpeed?val.toFixed(2)+' bytes/s':'95% paired interval '+c.toFixed(5)+' to '+d.toFixed(5);
  const shape=isSpeed?'<div class="bar" style="width:'+val/5+'%;background:'+colors[c]+'"></div>':'<div class="line" style="left:'+c/.0004+'%;width:'+(d-c)/.0004+'%"></div><div class="dot" style="left:'+val/.0004+'%"></div>';
  html+='<div class="row '+(i>0&&(isSpeed?[3,5]:[2,4]).includes(i)?'first':'')+'" title="'+title+'"><span>'+name+'</span><div class="track" style="background-size:'+(isSpeed?20:25)+'% 100%">'+shape+'</div><span class="value">'+(isSpeed?val.toFixed(1):'+'+val.toFixed(5))+'</span></div>';
 });
 html+='<div class="row" style="height:18px"><span></span><div class="scale">'+(isSpeed?['0','100','200','300','400','500']:['0','.01','.02','.03','.04']).map((s,i,a)=>'<span style="left:'+i*100/(a.length-1)+'%">'+s+'</span>').join('')+'</div></div>';
 html+='<p class="note">'+(isSpeed?'Same 255-byte tail after prefill. Both vectorized FP16 and rescheduled BC5 are review kernels. The 377 and 451 bytes/s in the original log were for unconditional pooling.':'Each dot compares a pooling rule with unpooled BC5 on the same 16 records. Lines show 95% paired bootstrap intervals. Shuffling preserves each frozen mask’s group count.')+'</p>';
 document.getElementById('content').innerHTML=html;
}
document.getElementById('speed').onclick=()=>show(true);
document.getElementById('quality').onclick=()=>show(false);show(true);
</script></body></html>
"""
(out/'controls.html').write_text(page.replace('__SPEED__',json.dumps(rows)).replace('__QUALITY__',json.dumps(points)))

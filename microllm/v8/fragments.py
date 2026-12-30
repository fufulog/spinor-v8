"""Share the exact CPU recurrences without editing the archived V7 engine."""
from pathlib import Path
import hashlib
import sys
src=Path('v7/spinor_cpu.h')
p=src.read_bytes()
known=next(x.split()[0] for x in Path('runs/v8/inputs.sha256').read_text().splitlines() if x.endswith('  '+str(src)))
if hashlib.sha256(p).hexdigest()!=known:
    raise SystemExit('archive changed, verify fragments first')
lines=p.decode().splitlines()
parts={
  'ngram':[(373,445),(451,453),(457,459)],
  'start':[(472,480)],
  'heads':[(486,490),(492,647)],
  'ff':[(715,720)],
  'end':[(746,782),(787,788)]
}
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
for name,ranges in parts.items():
    text=''
    for lo,hi in ranges:
        text+=f'#line {lo} "{src}"\n'+'\n'.join(lines[lo-1:hi])+'\n'
    text=text.replace('int pos = s->pos;', 'int pos = s->pos+q;')
    (out/('v7_'+name+'.inc')).write_text(text)

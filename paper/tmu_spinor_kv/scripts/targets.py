"""Regenerate the four padded P1 inputs and all 18 far live-test prompts."""
import hashlib, json, runpy, sys
from pathlib import Path
out=Path(__file__).resolve().parents[1]
build=out/'build'
micro=out.parents[1]/'microllm'
sys.dont_write_bytecode=True
p=micro/'v8/eval_p1_8k_live.py'
live=runpy.run_path(str(p))
cases=live['build_8k_live_jobs']()
names=live['PROBE_CASES']
meta=[]
buf=bytearray()
with (build/'live_jobs.bin').open('wb') as f:
    for i,z in enumerate(cases):
        if z['dist']<4096: continue
        assert i>=12
        prompt=z['prompt'].encode()
        ref=z['ref'].encode()
        episode=prompt+ref
        assert len(episode)<8192 and not b'\0' in episode and prompt.endswith(b'{\n')
        f.write(episode+b'\0')
        selected=i in (12,13,18,24)
        if selected:buf.extend(episode.ljust(8193,b'\n'))
        meta.append(dict(job=i,label=z['id'],kind='live',selected=selected,distance=z['dist'],case=i%6,
                         names=names[i%6][1:5],body=z['ref'],start=len(prompt),length=len(episode)))
assert len(buf)==32772 and len(meta)==18
(build/'four_padded.bin').write_bytes(buf)
(build/'hybrid.cu').write_text('#define V8_BC5_KV_SIM 3\n'+(build/'full.cu').read_text())
(out/'data/live_jobs.json').write_text(json.dumps(meta,indent=2)+'\n')
with (out/'data/targets.sha256').open('w') as f:
    for path in (p, micro/'runs/v8/eval_p1_live_v8_p1_ma8k.json',build/'four_padded.bin',build/'live_jobs.bin',build/'episodes.bin'):
        f.write(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(micro.parent))+'\n')
sel=[z for z in meta if z['selected']]
print([(z['label'],z['start']-1,len(z['body']),8193-z['length']) for z in sel])
print('Prompt, target, padding',sum(z['start']-1 for z in sel),sum(len(z['body']) for z in sel),sum(8193-z['length'] for z in sel))

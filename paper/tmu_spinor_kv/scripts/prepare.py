#!/usr/bin/env python3
"""Generate a batch-parallel copy of the T=1 decoder for teacher-forced controls."""
import hashlib, json, random, runpy, shutil, sys
from pathlib import Path
sys.dont_write_bytecode=True
out=Path(__file__).resolve().parents[1]
micro=out.parents[1]/'microllm'
v=micro/'v8'
build=out/'build'
raw=out/'data/raw'
for path in (build/'src',build/'cache',raw):
    path.mkdir(exist_ok=True,parents=True)
for ext in ('cu','ptx'):
    f=micro/'src'/('kernels_v2.'+ext)
    if f.exists(): shutil.copy2(f, build/'src'/f.name)
# Same setup as shipping mip benchmark. CUDA compilation and PTX cache stay in build/.
source=(v/'v8_stream.cu').read_text()
header=(v/'v8_layout.h').read_text()+(micro/'runs/v8/build/v8_ridge_hdr.cu').read_text()
mip='#define V8_TMU_MIPMAP 1\n'+header+source
assert mip==(micro/'runs/v8/build/v8_stream_mip.cu').read_text()
(build/'mip.cu').write_text(mip)
(build/'full.cu').write_text('#define V8_CTX8K 1\n'+header+source)
# Q4 in the original does not implement pooling. Use the unchanged T1 equations
# in a separate block for every query, with no inter-query averaging or shared mask race.
t=mip[mip.index('VG v6_tmu_attn_t1('):mip.index('// ZERO-SPILL Q4-batched')]
assert t.count('int pos_t=s->pos;')==1
t=t.replace('v6_tmu_attn_t1(', 'review_batch(').replace('int pos_t=s->pos;', 'int u=blockIdx.y; int pos_t=s->pos+u;')
for field in ('agg','maxs','den','rotq'):
    t=t.replace('b->'+field+'[0]', 'b->'+field+'[u]')
assert 'b->rotq[0]' not in t and 'b->agg[0]' not in t
(build/'batched.cu').write_text(mip+'\n'+t)
engine=(v/'v8_engine.h').read_text()
orig='else     launch_grid_s(gpu_fn(e->mod,"v6_tmu_attn_q4"),VH*VTMU_SPLITS,(T+3)/4,256,ta,e->loc);'
assert engine.count(orig)==1
engine=engine.replace(orig,'else if (review_batch) launch_grid_s(gpu_fn(e->mod,"review_batch"),VH*VTMU_SPLITS,T,256,ta,e->loc);\n            '+orig)
(build/'review_engine.h').write_text('static int review_batch=0;\n'+engine)
bench=(v/'bench_tmu_mipmap.c').read_text()
(build/'review_util.h').write_text(bench[bench.index('static double bpb_logits'):bench.index('int main(')])
# 16 distinct NUL-delimited documents, 8,192 inputs and the valid next byte.
b=(micro/'data/blood_test.bin').read_bytes()
offset=0
elig=[]
for i,d in enumerate(b.split(b'\0')):
    if len(d)>=8193:
        elig.append((i,offset,len(d)))
    offset+=len(d)+1
sample=random.Random(20261229).sample(elig,16)
p=(out/'data/windows.tsv')
p.write_text(''.join('%d\t%d\t%d\n'%r for r in sample))
assert len(set(b[s:s+8193] for _,s,n in sample))==16
# Source probes plus a helper/field renaming that breaks the class-name hint.
probe=runpy.run_path(str(v/'probe_8k_retrieval.py'))
episodes=probe['build_probe_episodes'](probe['load_filler_blob']())
metadata=[]
with (build/'episodes.bin').open('wb') as f:
    for kind in ('original','nonce'):
        for ei,(d,ep) in enumerate(episodes):
            if d<4096: continue
            ci=ei%8
            _,h,a,b1,c,*_=probe['PROBE_CASES'][ci]
            names=[h,a,b1,c]
            prompt,body=ep.rsplit(b'{\n',1)
            prompt+=b'{\n'
            head,rest=prompt.split(b'// --- intervening',1)
            if kind=='nonce':
                rng=random.Random(92061+ei)
                repl=[''.join(rng.choice('abcdefghijklmnopqrstuvwxyz') for _ in name) for name in names]
                for old,new in zip(names,repl):
                    assert old.encode() in head and old.encode() in body
                    head=head.replace(old.encode(),new.encode())
                    body=body.replace(old.encode(),new.encode())
                names=repl
                assert all(name.encode() not in rest for name in names)
                prompt=head+b'// --- intervening'+rest
            ep=prompt+body
            assert len(ep)<8192 and not b'\0' in ep
            f.write(ep+b'\0')
            metadata.append(dict(kind=kind,distance=d,case=ci,names=names,body=body.decode(),start=len(prompt),length=len(ep),filler_collisions=[name for name in names if name.encode() in rest]))
(out/'data/probes.json').write_text(json.dumps(metadata,indent=2)+'\n')
assert len(metadata)==48
paths=[v/f for f in ['v8_engine.h','v8_shared.h','v8_layout.h','v8_stream.cu','v8_bc5_kv.cu','engine_v8.c','bench_bc5_kv.c','bench_tmu_mipmap.c','eval_bc5_bpb.c','bench_v8_tmu_engine.c','test_bc5_spinor_codec.c','probe_8k_retrieval.py']]
paths += [micro/'runs/v8/build/v8_ridge_hdr.cu',micro/'runs/v6/build/api.h',micro/'runs/v8/pretrain_12l_27m/v8_base_8k.bin',micro/'data/blood_test.bin',micro/'data/blood_val.bin',micro/'src/gpu_rt.h',micro/'src/kernels_v2.cu',micro/'src/kernels_v2.ptx']
paths += [micro/'runs/v8'/s for s in ['bench_bc5_kv.log','bench_tmu_mipmap.log','bench_v8_tmu_engine_v3.log','eval_bc5_bpb.log']]
with (out/'data/inputs.sha256').open('w') as f:
    for file in paths:
        f.write(hashlib.sha256(file.read_bytes()).hexdigest()+'  '+str(file.relative_to(micro.parent))+'\n')
print('Eligible documents',len(elig),'sample',sample,'probes',len(metadata))
print('Filler collisions',[(m['case'],m['distance'],m['filler_collisions']) for m in metadata if m['filler_collisions']])

"""Batch the original CPU recurrence across exact common prompt prefixes."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import struct
import subprocess
from time import perf_counter

from cases import MICRO, OUT, BASE, SETS, digest

PREFIX=OUT/"build/prefix"


def model_path(name):
    if name=="v11":
        return BASE
    if name=="coder":
        return MICRO/"ckpts/blood_v7_6l_coder_v3_gpu_iid.bin"
    path=OUT/"train"/name/"model.bin"
    info=json.loads(path.with_name("manifest.json").read_text())
    if digest(path)!=info["model_sha"]:
        raise ValueError("Checkpoint changed after training")
    return path


def chunk(params):
    checkpoint, limit, ordered=params
    blob=bytearray(struct.pack("<I",len(ordered)))
    for text,kind in ordered:
        data=text.encode()
        blob.extend(struct.pack("<II",kind,len(data)))
        blob.extend(data)
    proc=subprocess.run([PREFIX,checkpoint,str(limit)],input=blob,capture_output=True,timeout=600)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[:500])
    out,stats=proc.stdout,json.loads(proc.stderr)
    values={}
    pos=0
    for text,kind in ordered:
        n,=struct.unpack_from("<I",out,pos)
        pos+=4
        raw=out[pos:pos+n]
        pos+=n
        assert len(raw)==n
        if kind==0:
            v=raw.decode("utf-8","replace")
        else:
            v=struct.unpack("<256f",raw)
            assert all(map(math.isfinite,v))
        values[text,kind]=v
    assert pos==len(out)
    return values,stats


def run(checkpoint,requests,workers=6,limit=160):
    start=perf_counter()
    ordered=sorted(set(requests))
    assert ordered
    # Keep near-neighbours on the same worker. Slice the sorted table by byte cost.
    parts=[]
    total=sum(len(x)+(50 if not k else 0) for x,k in ordered)
    upto=0
    for item in ordered:
        if upto*workers>=len(parts)*total:
            parts.append([])
        parts[-1].append(item)
        upto+=len(item[0])+(50 if not item[1] else 0)
    result,stats={},{}
    with ThreadPoolExecutor(len(parts)) as pool:
        for mapping,cost in pool.map(chunk,[(checkpoint,limit,p) for p in parts]):
            result.update(mapping)
            for k,v in cost.items():
                stats[k]=stats.get(k,0)+v
    stats.update(seconds=round(perf_counter()-start,3),workers=len(parts),queries=len(ordered))
    return result,stats


def logprobs(z):
    m=max(z)
    c=m+math.log(sum(math.exp(x-m) for x in z))
    return [x-c for x in z]


def memory(prompt):
    # This parser uses only the prompt. Fail closed outside the supported format.
    words=prompt.splitlines()[2].replace(","," ").replace("."," ").split()
    ops=[t for t in words if t in "+-*^&|<>" and len(t)==1]
    if len(set(ops))!=2 or len(ops)!=2 or prompt.count("\npub fn ")!=2:
        raise ValueError("not a two-operation example")
    body=prompt.split("\npub fn ",1)[1].split("{\n",1)[1].split("\n}\n",1)[0]+"\n}"
    positions=[i for i,s in enumerate(body) if s in ops]
    if len(positions)!=1:
        raise ValueError("ambiguous edit position")
    j=positions[0]
    return body, j, body[j], next(k for k in ops if k!=body[j])


def parity():
    rows=json.loads((SETS/"dev.json").read_text())
    prompts=[r["prompt"] for r in rows[:8]]+[rows[k]["prompt"] for k in (20,45,68,81)]
    requests=[]
    expected={}
    for p in prompts:
        body,j,old,new=memory(p)
        assert p.endswith("{\n")
        requests.extend([(p,0),(p,1),(p+body[:j],1)])
        expected[p]=(old,new,body[:j])
    vals,stats=run(BASE,requests,workers=2)
    def standalone(p):
        import tempfile
        base=[MICRO/"v11/gen_cpu","--load",BASE,"--prompt",p,"--temp","0","--rep-pen","1.0",
              "--max-tokens","160","--stop-brace"]
        raw=subprocess.check_output(base,timeout=30).decode(errors="replace")
        assert raw==vals[p,0],(p,raw,vals[p,0])
        old,new,prefix=expected[p]
        for op in [old,new]:
            with tempfile.NamedTemporaryFile() as f:
                f.write(op.encode())
                f.flush()
                line=subprocess.check_output(base[:3]+["--prompt",p+prefix,"--score-body",f.name],timeout=30)
                bpb=float(line.split()[0])
                assert abs(bpb+logprobs(vals[p+prefix,1])[ord(op)]/math.log(2))<2e-6
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(standalone,prompts))
    print("matched 12 serial completions and 24 serial scores",stats)


if __name__=="__main__":
    parity()

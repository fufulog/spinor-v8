"""Check native 256 KiB byte KV, multi-turn continuity and distant field completion.

Run from microllm. Needs the released V8 coder, no training data. This is a
controlled retrieval probe, not a compiler grade or a measure of general chat.
"""
import argparse
import hashlib
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

from eval_p1_8k_live import diverse_valid_filler
from kv_session import Session


NAMES = """Juniper Briar Horizon Glider Quartz Lagoon Beacon Willow
Harbor Mesa Timber Dune Coral Valley Blossom River
Ridge Cypress Fern Birch Echo Grove Ember Jasper
Cloud Prairie Maple Summit Canyon Meadow Larch Stone""".split()
FIELDS = """apricot barnacle clover drizzle elm frost gravel hazel
ivy jacket kernel lilac moss nutmeg olive pepper
quartz reed syrup trail unit violet willow yarn
alpine breeze copper denim ember fog garden honey""".split()


def build_stream(cap, seed):
    rng = random.Random(seed)
    fields = rng.sample(FIELDS, len(FIELDS))
    names = rng.sample(NAMES, len(NAMES))
    # The actual query/followup fits after the shared prefix. Leave a partial
    # quad at the mark to exercise BC5 rollback after an incomplete block.
    tip = cap - 257
    stream = bytearray(b"namespace sandbox\n\n")
    filler = iter(diverse_valid_filler(cap + 8192, seed).encode().split(b"\n\n"))
    entries = []
    for i, (name, field) in enumerate(zip(names, fields)):
        target = int(i * (tip - 1536) / (len(names) - 1))
        while len(stream) < target:
            stream.extend(next(filler) + b"\n\n")
        if len(stream) + 128 >= tip - 1024:
            raise ValueError("prefix too small")
        start = len(stream)
        stream.extend(f"@derive(Copy)\npub struct {name} {{\n    pub {field}: u64,\n}}\n\n".encode())
        entries.append((name, field, start, len(stream)))
    for fragment in filler:
        if len(stream) + len(fragment) + 2 > tip:
            break
        stream.extend(fragment + b"\n\n")
    stream.extend(b"\n" * (tip - len(stream)))
    assert len(stream) == tip
    return bytes(stream), entries


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_rows(s, stream):
    # Sample identical offsets in every page. Force split commits at page
    # boundaries with uneven turns. Compare K/V separately, not just G.
    samples = {}
    ends = {len(stream), 4097}
    for page in range(0, len(stream), 65536):
        ends.update(page + off for off in (29, 8193, 32767, 65531, 65543))
    ends.update(range(6151, len(stream), 7919))
    start = time.monotonic()
    calls = 0
    for end in sorted(e for e in ends if 0 < e <= len(stream)):
        r = s.append(stream[s.pos:end])
        calls += 1
        assert r["pos"] == end
        for page in range(0, end, 65536):
            for offset in (0, 3, 17, 8191, 32750, 65532, 65535):
                at = page + offset
                if at < (end // 4) * 4 and at not in samples:
                    row = s.row(at)
                    assert all(math.isfinite(x) for x in row)
                    samples[at] = digest(row)
        if end % 65536 == 29 or end == len(stream):
            print(f"{end:,} bytes, {calls} appends, {time.monotonic()-start:.1f}s", flush=True)
    elapsed = time.monotonic() - start
    k_v = set()
    for at, original in samples.items():
        row = s.row(at)
        if digest(row) != original:
            raise RuntimeError(f"changed cold KV at {at}")
        # Layer 0 also depends on recent bytes. Use the entire stack for
        # alias detection because a repeated prefix can give identical K0.
        k_v.add(digest(b"".join(row[i:i+1024].tobytes() for i in range(0,len(row),1032))))
    assert len(k_v) == len(samples), "two sampled KV rows alias"
    return dict(appends=calls, rows=len(samples), seconds=elapsed, prefix_sha256=digest(stream))


def inspect_decay(s):
    def g(row):
        return [row[j*1032+1024+h] for j in range(s.info["layers"]) for h in range(8)]
    now = g(s.row(s.pos//4*4-1))
    by_age = {}
    for start in [0, s.pos//4, s.pos//2, s.pos*3//4, s.pos-8192, s.pos-2048]:
        gaps = [x-y for x, y in zip(now, g(s.row(start)))]
        assert min(gaps) >= 0
        by_age[start] = dict(min=min(gaps), median=statistics.median(gaps), max=max(gaps),
                             over_100=sum(x>100 for x in gaps), under_5=sum(x<5 for x in gaps))
    return by_age


def fixture_query(name):
    return f"/// Return the only field of p.\npub fn read_value(p: {name}) -> u64 {{\n    p.".encode()


def compare_turns(s, query):
    s.mark()
    s.append(query)
    z = s.logits()
    generated = s.generate(32)
    s.back()
    for i in range(0, len(query), 11):
        s.append(query[i:i+11])
    other = s.logits()
    split = s.generate(32)
    s.back()
    s.append(query)
    assert s.logits() == z, "changed logits after restoring a branch"
    assert s.generate(32) == generated, "rejected branch polluted replay"
    s.back()
    return dict(max_logit_diff=max(abs(a-b) for a,b in zip(z,other)),
                identical_bytes=sum(a==b for a,b in zip(generated,split)),
                generated=len(generated), exact_replay=True)


def probe(s, entries, bias, modes):
    s.mark()
    results = []
    for i, (name, field, begin, end) in enumerate(entries):
        query = fixture_query(name)
        row = dict(name=name, field=field, start=begin, end=end, answers={})
        for mode in modes:
            s.back()
            if mode=="auto":
                found=s.turn(query,bias=bias)["focus"]
                row["selected"] = [found[0].decode(), *found[1]] if found else None
            elif mode=="recent":
                s.window(8192)
            elif mode=="dense":
                s.dense()
            elif mode=="focus":
                s.focus(begin,end,bias)
            elif mode=="wrong":
                s.focus(*entries[(i+1)%len(entries)][2:],bias)
            elif mode!="full":
                raise ValueError(mode)
            if mode!="auto":
                s.append(query)
            z = s.logits()
            mx = max(z)
            p = math.exp(z[ord(field[0])]-mx)/sum(math.exp(x-mx) for x in z)
            answer = s.generate(12)
            hit = re.match(rb"[a-zA-Z_][a-zA-Z0-9_]*", answer)
            value = hit[0].decode("ascii") if hit else ""
            row["answers"][mode] = dict(value=value, exact=value==field, initial_p=p)
        results.append(row)
        print(name, field, {k:v["value"] for k,v in row["answers"].items()}, flush=True)
    s.back()
    return results


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--fp16",action="store_true")
    ap.add_argument("--capacity",type=int,default=262144,choices=[16384,32768,65536,131072,262144])
    ap.add_argument("--seed",type=int,default=2061)
    ap.add_argument("--bias",type=float,default=0.)
    ap.add_argument("--modes",nargs="+",default=["recent","full","auto","wrong","dense"])
    a=ap.parse_args()
    stream,entries=build_stream(a.capacity,a.seed)
    with Session(a.checkpoint,a.capacity,fp16=a.fp16) as s:
        print(s.info,flush=True)
        report=dict(seed=a.seed,bias=a.bias,checkpoint_sha256=digest(a.checkpoint.read_bytes()),session=s.info)
        report["prefill"]=check_rows(s,stream)
        report["decay"]=inspect_decay(s)
        print(report["decay"],flush=True)
        report["continuity"]=compare_turns(s,fixture_query(entries[0][0]))
        print(report["continuity"],flush=True)
        report["cases"]=probe(s,entries,a.bias,a.modes)
        report["hits"]={m:sum(r["answers"][m]["exact"] for r in report["cases"]) for m in a.modes}
        start=time.monotonic()
        final=s.generate(s.capacity-s.pos)
        report["end"]=dict(pos=s.pos, generated=len(final), seconds=time.monotonic()-start)
        assert s.pos==s.capacity
        try:
            s.append(b"x")
        except ValueError:
            pass
        else:
            raise RuntimeError("overflow accepted")
        assert s.back()["pos"]==len(stream)
        print(report["hits"],report["end"],flush=True)
        a.out.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()

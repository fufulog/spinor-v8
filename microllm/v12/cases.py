"""Counterbalanced one-edit Blood tasks. No model or decoder dependency."""
import hashlib
import itertools
import json
import random
from pathlib import Path

MICRO = Path(__file__).resolve().parents[1]
OUT = MICRO / "runs/v12"
SETS = OUT / "sets"
HEADER = "namespace sandbox\n\n"
BASE = MICRO / "ckpts/blood_v7_6l_spec_ground_gpu.bin"
SEED = 20261229

# A question mark denotes the one varying operator. Use only trusted
# generator expressions below to construct the independent numerical fixtures.
# f, b, c distinguish f32 arithmetic, bit operations and comparisons.
TRAIN = [
    ("linear", "f", "+-", "X ? Y"),
    ("left_scale", "f", "+-", "X * Y ? Z"),
    ("right_scale", "f", "+-", "X ? Y * Z"),
    ("scalar", "f", "+*", "X ? Y"),
    ("bias", "f", "-*", "X ? (Y + Z)"),
    ("bits", "b", "&|", "X ? Y"),
    ("union", "b", "^|", "X ? Y"),
    ("xor", "b", "^&", "X ? Y"),
    ("shift", "b", "^|", "(X << 1u64) ? Y"),
    ("mask", "b", "^&", "X ? (Y | Z)"),
    ("threshold", "c", "<>", "X ? Y"),
    ("test_mask", "c", "<>", "(X & Y) ? Z"),
]
DEV = [
    ("weighted", "f", "+-", "X * 2.0f32 ? Y * Z"),
    ("triple", "f", "+*", "(X - Y) ? Z"),
    ("bits_shift", "b", "&|", "(X >> 1u64) ? Y"),
    ("joint", "b", "^&", "(X | Y) ? Z"),
    ("low", "c", "<>", "X ? (Y & Z)"),
    ("flip", "b", "^|", "X ? (Y << 1u64)"),
]
FINAL = [
    ("two_products", "f", "+-", "X * Y ? Z * W"),
    ("offset", "f", "+*", "(X - Y) ? (Z - W)"),
    ("divisor", "f", "-*", "(X ? Y) / 2.0f32"),
    ("squares", "f", "+-", "X * X ? Y * Y"),
    ("parity", "b", "&|", "(X ^ Y) ? (Z ^ W)"),
    ("halves", "b", "^|", "(X >> 2u64) ? (Y << 2u64)"),
    ("two_masks", "b", "^&", "(X | Y) ? (Z | W)"),
    ("branch", "c", "<>", "(X ^ Y) ? (Z ^ W)"),
    ("temp_product", "f", "+-", "let inner = X * Y\n    inner ? (Z / 2.0f32)"),
    ("temp_bits", "b", "&|", "let part = X ^ Y\n    part ? (Z >> 1u64)"),
    ("temp_cmp", "c", "<>", "let pw = X | Y\n    pw ? (Z & W)"),
    ("temp_pair", "b", "^|", "let low = X & Y\n    let high = Z & W\n    low ? high"),
]
PAIRS = {
    "train": ["elm oak", "red tan", "ice fog", "jet ash", "sky sea", "day sun",
              "nut yam", "fan rod", "pin box", "bee ant", "gem wax", "key pad"],
    "dev": ["bay hut", "ivy orb", "cat dog", "map bow", "art spa", "tip rag"],
    "final": ["zen lux", "rib hay", "jug fin", "ale dew", "fir web", "mud fox",
              "wolf hare", "blue gold", "tide wave", "fern palm", "soil rain", "dawn dusk"],
}
VARS = {
    "train": ["a b c d", "p q r s", "x y z w", "u v h k", "a y m n", "s t u v", "v q x z", "g h i j"],
    "dev": ["u0 u1 u2 u3", "f g j k"],
    "final": ["lo mid hi top", "vx vy vz vw", "m n j k", "ax bx cx dx", "a0 b0 c0 d0", "sun ice air sky"]
}
NAMES = {
    "train": [("example","solve"),("before","after"),("left_fn","right_fn"),
              ("sample","apply"),("first","second"),("source","target"),("given","wanted"),("prior","current")],
    "dev": [("guide","result"),("sample_fn","run_fn")],
    "final": [("basis","derive"),("previous","next_value"),("prototype","calculate"),("observed","requested")],
}
WORDS = {
    "+": ("addition","add","sum"), "-": ("subtraction","subtract","difference"),
    "*": ("multiplication","multiply","product"), "|": ("bitwise OR","OR","bitwise union"),
    "&": ("bitwise AND","AND","bitwise intersection"), "^": ("bitwise XOR","XOR","exclusive OR"),
    ">": ("greater than","greater than","strictly greater than"),
    "<": ("less than","less than","strictly less than"),
}


def dump(path, data):
    raw = json.dumps(data, sort_keys=True, indent=1).encode()+b"\n"
    frozen_write(path, raw)


def frozen_write(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError(f"Refusing to replace a different fixture at {path}")
    if not path.exists():
        path.write_bytes(raw)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def function(shape, vs, name):
    _, kind, _, expr = shape
    inputs = [v for v in "XYZW" if v in expr]
    dtype = "f32" if kind=="f" else "u64"
    result = "bool" if kind=="c" else dtype
    args = ", ".join(f"{v}: {dtype}" for v in vs[:len(inputs)])
    body = expr.translate(str.maketrans(dict(zip(inputs,vs))))
    return f"pub fn {name}({args}) -> {result} {{\n", "    "+body+"\n}\n"


def reference(shape, op, xs):
    expr=shape[-1].replace("? ",op+" ").replace("f32","").replace("u64","")
    variables=dict(zip("XYZW",xs))
    # Only immutable numeric templates in this file reach eval. No generated
    # bytes or prompt content are parsed here.
    for line in expr.splitlines():
        s=line.strip()
        if s.startswith("let "):
            key,rhs=s[4:].split(" = ")
            variables[key]=eval(rhs,{"__builtins__":{}},variables)
        else:
            return eval(s,{"__builtins__":{}},variables)
    raise ValueError(expr)


def fixtures(shape, op, name):
    kind=shape[1]
    count=sum(v in shape[-1] for v in "XYZW")
    points=[(0,0,0,0),(2,1,3,5),(1,4,3,2),(7,13,5,12),(15,3,0,7),
            (4,14,12,13),(17,19,8,1),(12,12,1,9),(127,128,254,3)]
    if kind=="f":
        points=points[:-1]+[(-1.5,0.5,3,-4),(-3,2,-1,.5)]
    else:
        points.extend([(0xabc1,0x5fe3,0xcba3,0x467b),(0xf8,0x83,0x74,0x55)])
    tests=['test "witness" {']
    outputs=[]
    for i,p in enumerate(points):
        args=", ".join((f"{float(x)}f32" if kind=="f" else f"{x}u64") for x in p[:count])
        y=reference(shape,op,p)
        outputs.append(y)
        if kind=="f":
            tests.append(f"    let y{i} = {name}({args})")
            tests.append(f"    assert(y{i} > {y-.0001:.5f}f32 && y{i} < {y+.0001:.5f}f32)")
        else:
            value=str(y).lower() if kind=="c" else f"{y}u64"
            tests.append(f"    assert({name}({args}) == {value})")
    return "\n".join(tests+["}",""]), outputs


def instructions(channel,tags,choices,given,want,style):
    x,y=tags
    a,b=choices
    if channel=="binding":
        pair=[f"Modes {x} and {y} use {a} and {b} in some order.",
              f"The two modes {x} and {y} use either {a} or {b}, once each.",
              f"One of {x} and {y} denotes {a}, the other denotes {b}."][style]
        ex=[f"Use mode {given}.", f"Apply {given}.",f"Selected here is {given}."][style]
        req=[f"Same calculation in mode {want}.", f"Repeat using {want}.",
             f"Keep the calculation but select {want}."][style]
    else:
        term=WORDS[want][style]
        pair=[f"Choose between {a} and {b}.",f"Alternatives are {a} or {b}.",
              f"The varying operator is one of {a} and {b}."][style]
        ex="Example calculation."
        req=[f"Same calculation using {term}.",f"Repeat using {term}.",
             f"Use the same form with {term}."][style]
    return f"/// {pair}\n/// {ex}\n",f"/// {req}\n"


def cases(split):
    rng=random.Random(SEED+17)
    nonces=rng.sample(range(26**3),1536)
    shapes={"train":TRAIN,"dev":DEV,"final":FINAL}[split]
    variants={"train":8,"dev":1,"final":2}[split]
    for i,shape in enumerate(shapes):
        for j in range(variants):
            vs=VARS[split][(i+j)%len(VARS[split])].split()
            tags=PAIRS[split][(i+3*j)%len(PAIRS[split])].split()
            assert len(tags[0])==len(tags[1])
            first,second=NAMES[split][(i+3*j)%len(NAMES[split])]
            demo_sig,body=function(shape,vs,first)
            sig,_=function(shape,vs,second)
            tests={op:fixtures(shape,op,second) for op in shape[2]}
            assert len(set(tuple(v[1]) for v in tests.values()))==2,shape
            style=(i+j)%2 if split=="train" else j*2 if split=="final" else 1
            for channel in ["binding","description"]:
                block=f"{split}.{shape[0]}.{j}.{channel}"
                for idx,(order,mode,req) in enumerate(itertools.product(range(2),repeat=3)):
                    ops=shape[2] if (i+j+order)%2==0 else shape[2][::-1]
                    # Hold the header and example tag fixed while reversing the binding.
                    # For descriptive controls, order indexes the operation-list permutation.
                    if channel=="binding":
                        ops=shape[2] if (i+j)%2==0 else shape[2][::-1]
                        src=ops[order]
                        target=ops[order ^ mode ^ req]
                        want=tags[req]
                    else:
                        src=ops[mode]
                        target=ops[req]
                        want=target
                    ex,query=instructions(channel,tags,ops,tags[mode],want,style)
                    ex_same,_=instructions(channel,tags,ops,tags[req],want,style)
                    # Different neutral names prevent copy-control duplicates. The
                    # same independent permutation applies to every training arm.
                    if split=="train":
                        n=nonces.pop()
                        suffix="_"+"".join(chr(97+(n//26**k)%26) for k in range(3))
                        demo_sig,_=function(shape,vs,first+suffix)
                    s=body.replace("?",src)
                    t=body.replace("?",target)
                    full=HEADER+ex+demo_sig+s+"\n"+query+sig
                    same=HEADER+ex_same+demo_sig+t+"\n"+query+sig
                    assert len(full)==len(same) and len(full+t)<=800
                    yield dict(key=f"{block}.{idx}",block=block,family=shape[0],style=style,channel=channel,
                               changed=src!=target,source=src,target=target,choices=ops,
                               prompt=full,agree=same,without=HEADER+ex.splitlines(keepends=True)[0]+query+sig,
                               sig=sig,body=t,example=s,position=body.index("?"),tests=tests[target][0])


def main():
    packs={split:list(cases(split)) for split in ("train","dev","final")}
    for split,rows in packs.items():
        assert len({r["prompt"] for r in rows})==len(rows)
        assert sum(r["changed"] for r in rows)*2==len(rows)
        for r in rows:
            assert r["body"][-3:]=="\n}\n" and r["prompt"].endswith(r["sig"])
        for r in rows[::2]:
            assert r["channel"] in ("binding","description")
        # A request stripped of the demonstration has two opposite answers.
        skipped={}
        for r in rows:
            if r["channel"]=="binding":
                skipped.setdefault(r["without"],[]).append(r["target"])
        assert all(len(set(v))==2 and v.count(v[0])*2==len(v) for v in skipped.values())
        print(split,len(rows),"prompts,",len(set(r["block"] for r in rows)),"blocks")
    for a,b in itertools.combinations(packs.values(),2):
        for col in ("body","prompt","family","sig"):
            common={r[col] for r in a}&{r[col] for r in b}
            assert not common, (col,list(common)[:2])
    for split,rows in packs.items():
        dump(SETS/f"{split}.json",rows)
    rng=random.Random(SEED)
    src=(MICRO/"data/blood_spec_ground_gpu_mix.bin").read_bytes().split(b"\0")[:-1]
    rng.shuffle(src)
    # Preserve an unchanged draw from the V11 mixture in both training arms.
    anchors=src[:len(packs["train"])//2]
    paired=[((r["prompt"]+r["body"]).encode(),(r["agree"]+r["body"]).encode()) for r in packs["train"]]
    paired.extend((a,a) for a in anchors)
    rng.shuffle(paired)
    for a,b in paired:
        assert len(a)==len(b) and a.rsplit(b"\npub fn ",1)[1]==b.rsplit(b"\npub fn ",1)[1]
        assert a.startswith(HEADER.encode()) and len(a)<=1024
    assert len(set(x[0] for x in paired))==len(set(x[1] for x in paired))
    for i,name in enumerate(("balanced","copy")):
        raw=b"".join(p[i]+b"\0" for p in paired)
        for split in ("dev","final"):
            assert not any(r["prompt"].encode() in raw or r["body"].encode() in raw for r in packs[split])
        frozen_write(SETS/f"{name}.bin",raw)
        print(name,len(paired),len(raw),"bytes,",len(set(p[i] for p in paired)),"unique")
    paths=[SETS/f"{split}.json" for split in packs]+[SETS/f"{name}.bin" for name in ("balanced","copy")]
    paths+=[BASE,MICRO/"src/engine_v2",MICRO/"src/kernels_v2.ptx"]
    frozen_write(SETS/"inputs.sha256","".join(f"{digest(p)}  {p.relative_to(MICRO)}\n" for p in paths).encode())


if __name__=="__main__":
    main()

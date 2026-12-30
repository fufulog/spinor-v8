"""Generate the training kernel from the pinned V8 reference."""
from pathlib import Path
import hashlib
p=Path("runs/v8/build/core_v.h")
sha=next(line.split()[0] for line in Path("runs/v9/inputs.sha256").read_text().splitlines() if line.endswith(" "+str(p)))
assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
s=p.read_text()
start=s.index("static inline void lin_fwd(")
edge=s.index("{",start)+1
s=s[:start]+'#include "fast.h"\n'+s[start:edge]+"""
    if (O>=VD && dense9_weights) {
        wide_fwd9(wr,wi,xr,xi,yr,yi,O,I);
        return;
    }
"""+s[edge:]
print(s)

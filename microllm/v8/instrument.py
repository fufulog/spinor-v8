"""Insert two readout calls in a generated copy of the frozen research kernel.

Each anchor must be unique. The historical V7 experiments stay byte-identical.
The new scalar has its own gradient and never aliases a trained parameter.
"""
from pathlib import Path
import hashlib
import sys

names = {'a': 'v7/analytic_subopt_bus.c', 'v': 'v7/v8_proto_ablation.c'}
mode = sys.argv[1]
src = names[mode]
inputs = {path: sha for sha, path in
          (line.split() for line in Path('runs/v8/inputs.sha256').read_text().splitlines())}
raw = Path(src).read_bytes()
if hashlib.sha256(raw).hexdigest() != inputs[src]:
    raise SystemExit(f'kernel changed: {src}')
s = raw.decode()

def sub(a, b):
    global s
    if s.count(a) != 1:
        raise SystemExit(f'anchor count {s.count(a)}: {a}')
    s = s.replace(a, b)

if mode == 'v':
    before = 'for (int v = 0; v < VVOC; v++) if (lg[v] > mx) mx = lg[v];'
    sub(before, 'read_port(t,x[t],lg,p);\n        ' + before)
    after = 'for (int v = 0; v < VVOC; v++) s->dlog[t][v] = (s->dlog[t][v]*invs - (v == y_tgt[t] ? 1.0f : 0.0f)) * sc;'
    sub(after, after + '\n            grad_port(g,s->dlog[t]);')
else:
    before = 'lg[v] = sc; if (sc > mx) mx = sc;\n        }'
    sub(before, '''lg[v] = sc;
        }
        read_port(t,x[t],lg,p);
        for (int v=0; v<AVOC; v++) if (lg[v] > mx) mx=lg[v];''')
    after = 'for (int v = 0; v < AVOC; v++) dlog[t][v] = (dlog[t][v]*invs - (v==y?1.0f:0.0f))*sc;'
    sub(after, after + '\n            grad_port(g,dlog[t]);')
print(f'#line 1 "{src}"')
# Do not compile the old experiment driver or duplicate large kernels per call site.
s = s[:s.index('int main(')]
func = "seq_fwd_bwd" if mode == 'v' else "a_seq_fwd_bwd"
sub("static double " + func + "(", "static __attribute__((noinline,noclone)) double " + func + "(")
print(s)


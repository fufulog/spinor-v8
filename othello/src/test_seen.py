from referee import *; from scf_py import *
R = Referee(); G = 1000
a, w = guided(R.cP, R.cO, 1, 1.0, G); R.line(f"first version, 1 sweep, x{G}", R.values(-a - odds(w, G)))
for sweeps, damp in ((1, 1.0), (2, 1.0), (4, 1.0), (4, 0.5), (8, 0.5)): a, w = guided_seen(R.cP, R.cO, sweeps, damp, G); R.line(f"measured spread, {sweeps} sweeps, damping {damp}, x{G}", R.values(-a - odds(w, G)))

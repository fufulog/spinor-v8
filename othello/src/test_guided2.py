import time; from referee import *; from scf_py import *
R = Referee()
for sweeps, damp, G in ((1, 1.0, 300), (2, 1.0, 300), (4, 0.5, 300), (6, 0.25, 300), (1, 1.0, 1000), (1, 1.0, 4000), (1, 1.0, 100), (1, 1.0, 30)):
    t = time.time(); a, w = guided(R.cP, R.cO, sweeps, damp, G); t = time.time() - t
    R.line(f"guide {sweeps} sweeps damp {damp}, x{G}: action+odds", R.values(-a - odds(w, G)), "%.0fs" % t)

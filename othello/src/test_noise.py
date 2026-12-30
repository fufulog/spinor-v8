import ctypes; from referee import *; from scf_py import *; from analytic import playouts
R = Referee(); k = int(R.start[700]); P, O = R.cP[:k], R.cO[:k]; mu, sd = np.empty(k), np.empty(k); sl.count_stats(k, u64p(P), u64p(O), f64p(mu), f64p(sd))
d, w = playouts(P, O, 3000); true = np.log((1 + w + 1e-3) / (1 - w + 1e-3)); e = 64 - popcount(P | O)
m0 = np.sqrt(64) ; old = scf(P, O, 0, 1.0, end=1)[:, 0] - scf(P, O, 0, 1.0, end=0)[:, 0]; new = scf(P, O, 0, 1.0, end=2)[:, 0] - scf(P, O, 0, 1.0, end=0)[:, 0]
print("true odds against the closed form, random play: slope and correlation"); c = np.abs(true) < 6
for n, v in (("independent squares", old), ("propagated noise", new)): print("  %-22s slope %.2f (1 = honest)  corr %.3f" % (n, (true[c] * v[c]).sum() / (v[c] ** 2).sum(), np.corrcoef(true[c], v[c])[0, 1]))
print("mean predicted sd of the final count: %.1f discs" % sd.mean())
for end in (1, 2):
    for sweeps, damp in ((0, 1.0), (1, 1.0), (2, 1.0), (4, 1.0), (4, 0.5), (8, 0.5)): R.line(f"{'independent' if end == 1 else 'propagated '} noise, {sweeps} sweeps, damping {damp}", R.values(-scf(R.cP, R.cO, sweeps, damp, end=end)[:, -1]))

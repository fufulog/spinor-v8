import ctypes; from referee import *; from scf_py import *
R = Referee(); k = int(R.start[600]); P, O = R.cP[:k].copy(), R.cO[:k].copy(); T = 40; ex, cl = np.empty((k, T)), np.empty((k, T))
sl.entropy_profile(k, u64p(P), u64p(O), 0, ctypes.c_double(1), 2000, T, f64p(ex), f64p(cl))
g = np.repeat(np.arange(600), np.diff(R.start)[:600]); cen = lambda v: v - (np.bincount(g, v) / np.bincount(g))[g]
print("ply  mean entropy true / closure   | among siblings: sd true, sd closure, correlation, sd of error")
for t in (0, 1, 2, 3, 4, 5, 6, 8, 10, 14, 20, 30):
    a, b = cen(ex[:, t]), cen(cl[:, t]); print(f"{t:3d}   {ex[:, t].mean():6.3f} {cl[:, t].mean():6.3f}   | {a.std():.3f} {b.std():.3f} {np.corrcoef(a, b)[0, 1]:.3f} {(a - b).std():.3f}")
sg = (-1.0) ** np.arange(T); A, B = cen((ex * sg).sum(1)), cen((cl * sg).sum(1)); print("whole action: sd true %.3f, closure %.3f, correlation %.3f, slope %.2f" % (A.std(), B.std(), np.corrcoef(A, B)[0, 1], (A * B).sum() / (B * B).sum()))
for K in (1, 2, 3, 4, 6, 8, 12): mixd = np.where(np.arange(T) < K, ex, cl); C = cen((mixd * sg).sum(1)); print(f"exact for the first {K:2d} plies, closure after: correlation with truth {np.corrcoef(A, C)[0,1]:.3f}, error sd {(A-C).std():.3f}")

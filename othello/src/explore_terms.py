"""Which families of terms explain what a deep search sees and the present formula misses? Held-out error in discs."""
import time; from arena import *; import engine as E, torch
name = "a"; k = np.load(os.path.join(ROOT, "runs/engine", name + ".npy")); law = np.load(os.path.join(ROOT, "runs/engine", name + "_law.npy")); rng = np.random.default_rng(5); t0 = time.time()
def selfplay(G, budget, seed, eps=.04):
    me = E.Engine(k, budget, 10, cut=1.0, law=law); P, O = random_positions(G, 8, seed); outP, outO, gid = [], [], []; g = np.arange(G)
    for ply in range(8, 62):
        pas = (mobility(P, O) == 0) & (mobility(O, P) != 0); P[pas], O[pas] = O[pas].copy(), P[pas].copy()
        live = mobility(P, O) != 0; P, O, g = P[live].copy(), O[live].copy(), g[live]
        if len(P) == 0: break
        outP.append(P); outO.append(O); gid.append(g); mv = me.moves(P, O, None); off, _, _, legal = children(P, O); r = rng.random(len(P)) < eps
        rnd = legal[off[:-1] + (rng.random(len(P)) * np.diff(off)).astype(int)]; mv = np.where(r, rnd, mv).astype(np.int8); P, O = apply(P, O, mv)
    return np.concatenate(outP), np.concatenate(outO), np.concatenate(gid)
f = os.path.join(ROOT, "runs/engine/explore.npz")
if not os.path.exists(f):
    P, O, g = selfplay(12000, 5000, 77); e = 64 - popcount(P | O); keep = (e >= 5) & (rng.random(len(P)) < .6); P, O, g = P[keep], O[keep], g[keep]
    E.set_constants(k); E.select(1.3, law); y, n = E.values(P, O, 8, 14); y = np.clip(y, -40, 40); np.savez(f, P=P, O=O, g=g, y=y)
z = np.load(f); P, O, g, y = z["P"], z["O"], z["g"], z["y"]; E.set_constants(k); e = 64 - popcount(P | O); print(len(P), "positions", flush=True)
s = planes(P, O); em = 1 - np.abs(s); em_ = em.copy(); em_[:, [27, 28, 35, 36]] = 0
R = [np.arange(64).reshape(8, 8)]
for _ in range(3): R.append(np.rot90(R[-1]))
R += [x.T for x in R]; perms = np.array([r.reshape(-1) for r in R])
def orbit(tuples):
    """Group index of each tuple of squares under the board's 8 symmetries."""
    c = np.stack([perms[a][tuples] for a in range(8)]); key = np.zeros(c.shape[:2], np.int64)
    for i in range(tuples.shape[1]): key = key * 64 + c[:, :, i]
    return np.unique(key.min(0), return_inverse=True)[1]
S, Em = torch.tensor(s, device="cuda"), torch.tensor(em, device="cuda")
def tie(tuples, prod):
    gidx = torch.tensor(orbit(tuples), device="cuda"); out = torch.zeros(len(P), int(gidx.max()) + 1, device="cuda")
    for i in range(0, len(tuples), 256): out.index_add_(1, gidx[i:i+256], prod(tuples[i:i+256]))
    return out
def inside(r, c): return 0 <= r < 8 and 0 <= c < 8
near = np.array([(i, (i // 8 + a) * 8 + i % 8 + b) for i in range(64) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b) and inside(i // 8 + a, i % 8 + b)])
allp = np.array([(i, j) for i in range(64) for j in range(64) if i != j and j not in (27, 28, 35, 36)])
edge = [list(range(8)), list(range(56, 64)), list(range(0, 64, 8)), list(range(7, 64, 8))]; ep = np.array([(a, b) for L in edge for a in L for b in L if a != b])
line3 = np.array([(i, i + d, i + 2 * d) for i in range(64) for a, b in ((0, 1), (1, 0), (1, 1), (1, -1), (0, -1), (-1, 0), (-1, -1), (-1, 1)) for d in (8 * a + b,) if inside(i // 8 + 2 * a, i % 8 + 2 * b)])
se = lambda t: S[:, t[:, 0]] * Em[:, t[:, 1]]
base = torch.tensor(E.features(P, O), device="cuda"); lm = base[:, :4]
ed3 = torch.tensor(s.astype(int) + 1, device="cuda")
def edge_table(sqs_list):
    out = torch.zeros(len(P), 3 ** len(sqs_list[0]), device="cuda", dtype=torch.int8); r = torch.arange(len(P), device="cuda")
    for L in sqs_list:
        for LL in (L, L[::-1]) if len(sqs_list) == 4 else (L,):
            idx = sum(ed3[:, q] * 3 ** i for i, q in enumerate(LL)); swp = sum((2 - ed3[:, q]) * 3 ** i for i, q in enumerate(LL)); out[r, idx] += 1; out[r, swp] -= 1
    return out[:, :out.shape[1] // 2]
fam = {"present formula (19)": [base], "+ mobility products": [base, lm[:, :1] * lm[:, 1:2], lm ** 2, lm[:, :1] * lm[:, 2:3], lm[:, 1:2] * lm[:, 3:4]],
 "+ disc x empty neighbour": [base, tie(near, se)], "+ disc x empty, same edge": [base, tie(ep, se)], "+ disc x empty, any pair": [base, tie(allp, se)],
 "+ line triples disc.disc.empty": [base, tie(line3, lambda t: S[:, t[:, 0]] * Em[:, t[:, 2]] * (S[:, t[:, 1]] == -S[:, t[:, 0]]))],
 "+ edge triples (all 3-disc)": [base, tie(ep, se), tie(np.array([(a, b, c) for L in edge for a in L for b in L for c in L if a < b < c or a > b > c]), lambda t: S[:, t[:, 0]] * S[:, t[:, 1]] * S[:, t[:, 2]])],
 "+ full edge table (3280)": [base, edge_table(edge)]}
ph = torch.tensor(e, device="cuda"); Y = torch.tensor(y, device="cuda"); G = torch.tensor(g, device="cuda"); w = 1 / (1 + (Y / 16) ** 2)
for nm, L in fam.items():
    X = L if len(L) > 1 else L; tot = 0; cnt = 0; line = []
    for lo, hi in ((5, 12), (13, 20), (21, 28), (29, 36), (37, 44), (45, 52)):
        m = (ph >= lo) & (ph <= hi); tr, te = m & (G % 5 != 0), m & (G % 5 == 0); nf = sum(x.shape[1] for x in L); H = torch.zeros(nf, nf, device="cuda", dtype=torch.float64); q = torch.zeros(nf, device="cuda", dtype=torch.float64)
        for ii in torch.nonzero(tr)[:, 0].split(8192): A = torch.cat([x[ii].float() for x in L], 1).double(); B = A * w[ii, None]; H += B.T @ A; q += B.T @ Y[ii].double()
        H += torch.eye(nf, device="cuda") * 3.0
        c = torch.linalg.solve(H, q); r = torch.cat([torch.cat([x[ii].float() for x in L], 1).double() @ c for ii in torch.nonzero(te)[:, 0].split(8192)]) - Y[te]; line.append(float((r ** 2 * w[te]).sum() / w[te].sum()) ** .5); tot += float((r ** 2 * w[te]).sum()); cnt += float(w[te].sum())
    print(f"{nm:34s} {sum(x.shape[1] for x in L):5d} terms/phase  error {(tot/cnt)**.5:.3f}   by empties 5-12..45-52: " + " ".join("%.2f" % x for x in line), flush=True)

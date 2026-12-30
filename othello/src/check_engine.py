import time; from arena import *; import engine as E, check_edax
rng = np.random.default_rng(0); E.set_constants(np.zeros((E.NK, E.NF)))
P, O = random_positions(3000, 48, 5); t = time.time(); v, n = E.values(P, O, 1, 12); dt = time.time() - t
s, _ = check_edax.score(P, O, 21); print("12 empties: exact scores equal to Edax's:", int((s == v).sum()), "of", len(P), "| %.1fM nodes/s total" % (n / dt / 1e6))
P, O = random_positions(300, 44, 6); t = time.time(); v, n = E.values(P, O, 1, 16); dt = time.time() - t
s, _ = check_edax.score(P, O, 21); print("16 empties:", int((s == v).sum()), "of", len(P), "| %.1fM nodes/s, %.2fM nodes each" % (n / dt / 1e6, n / 300 / 1e6))
E.set_constants(rng.normal(size=(E.NK, E.NF)))                       # search = plain minimax, with any constants
def brute(p, o, d):
    if d == 0: return float(E.static(np.array([p]), np.array([o]))[0])
    a, b = np.array([p], np.uint64), np.array([o], np.uint64); off, cP, cO, mv = children(a, b)
    if not mobility(a, b)[0]: return -brute(o, p, d) if mobility(b, a)[0] else None
    out = []
    for x, y in zip(cP, cO):
        q, r = np.array([x]), np.array([y])
        if not mobility(q, r)[0] and not mobility(r, q)[0]: dd = int(popcount(r)[0] - popcount(q)[0]); e = 64 - int(popcount(q | r)[0]); out.append(float(dd + np.sign(dd) * e)); continue
        out.append(-brute(x, y, d - 1))
    return max(out)
P, O = random_positions(40, 30, 7); v, _ = E.values(P, O, 3, 0); w = [brute(p, o, 3) for p, o in zip(P, O)]; print("depth-3 search vs plain minimax, largest difference:", max(abs(a - b) for a, b in zip(v, w)))

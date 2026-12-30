"""Play sets of constants against Edax level 8 on the same openings. A set is 65 x 19 (one row per number of empties)."""
import hashlib; from arena import *; import engine as E; from edax_player import Edax
D = os.path.join(ROOT, "runs/engine"); LAW = np.load(D + "/a_law.npy"); em = np.arange(65)
def table(k):
    x = np.clip((em - 4) / 8, 0, 6); i = np.minimum(x.astype(int), 5); t = (x - i)[:, None]; return ((1 - t) * k[i] + t * k[i + 1]).astype(np.float32)
CACHE = D + "/matches"; os.makedirs(CACHE, exist_ok=True)
BUILD = open(os.path.join(ROOT, "src/engine.cpp"), "rb").read() + open(os.path.join(ROOT, "src/board.h"), "rb").read()
def play(sets, pairs=100, seed=9501, m=2, level=8):
    """Each match is stored under its constants, engine source, openings and budget, so a baseline is only ever played once."""
    out = {}
    for nm, k in sets.items():
        k = np.asarray(k, np.float32); f = os.path.join(CACHE, hashlib.sha1(BUILD + k.tobytes() + LAW.tobytes() + repr((pairs, seed, m, level)).encode()).hexdigest()[:16] + ".npy")
        if os.path.exists(f):
            r = np.load(f); q = r.reshape(-1, 2).mean(1); print(f"{nm[:28]:28s} vs Edax level {level}   {100*q.mean():5.1f}% ±{196*q.std(ddof=1)/len(q)**.5:4.1f}  ({len(r)} games, stored)", flush=True)
        else: r = match(E.Engine(k, m * 1e6, 20, nm[:28], 1.0, LAW), Edax(level), pairs, seed=seed)[2]["result"]; np.save(f, r)
        out[nm] = r
    return out

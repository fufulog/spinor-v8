"""Matches for the trained loops: each net searches `depth` plies (full width) and plays Edax and our other arms."""
import glob, hashlib, json, os, numpy as np, torch, adjoint as A
from arena import Player, ValuePlayer, children, mobility, popcount, match, ROOT
from edax_player import Edax

@torch.inference_mode()
def net_values(net, P, O, K=4):
    out = []
    for i in range(0, len(P), 8192):
        s = A.planes(*A.bits(P[i:i + 8192], O[i:i + 8192]))
        with torch.autocast("cuda", dtype=torch.bfloat16): out.append(net(s, K).float())
    return torch.cat(out).cpu().numpy()

def negamax(leaf, P, O, depth):
    """Full-width search, a whole layer of the tree per call. A pass is searched as the same side flipped."""
    if depth == 0: v = leaf(P, O)
    else:
        v = np.empty(len(P), np.float32); m = mobility(P, O) != 0; stuck = ~m & (mobility(O, P) != 0)
        if m.any():
            off, cP, cO, _ = children(P[m], O[m]); v[m] = np.maximum.reduceat(-negamax(leaf, cP, cO, depth - 1), off[:-1])
        if stuck.any(): v[stuck] = -negamax(leaf, O[stuck], P[stuck], depth - 1)
    over = (mobility(P, O) == 0) & (mobility(O, P) == 0)
    v[over] = np.sign(popcount(P[over]) - popcount(O[over]))       # a finished game is worth its result
    return v

def player(path, depth=3, K=4):
    d = torch.load(path, map_location="cpu", weights_only=True); net = A.Loop(d["kind"], d["C"]); net.load_state_dict(d["state"]); net.to(A.DEV).eval()
    leaf = lambda P, O: net_values(net, P, O, K)
    return ValuePlayer(lambda P, O: negamax(leaf, P, O, depth - 1), os.path.basename(path)[:-3])

if __name__ == "__main__":
    log = os.path.join(A.OUT, "matches.jsonl")       # a finished match is never replayed: same weights, level and code
    done = {json.loads(l).get("key") for l in open(log)} if os.path.exists(log) else set()
    code = open(__file__, "rb").read() + open(A.__file__, "rb").read()
    for path in sorted(glob.glob(os.path.join(A.OUT, "*.pt"))):
        me = None
        for level in (1, 3, 5):
            key = hashlib.sha1(code + open(path, "rb").read() + bytes([level])).hexdigest()[:16]
            if key in done: continue
            me = me or player(path)
            s, h, _ = match(me, Edax(level), 200, seed=4100 + level)
            with open(log, "a") as f: f.write(json.dumps(dict(net=me.name, edax=level, score=round(100 * s, 1), ci=round(100 * h, 1), key=key)) + "\n")

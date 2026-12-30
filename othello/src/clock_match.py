"""The screenshot's format: 50 games, at most 0.04 s per move. Each move is made for one game at a time and timed."""
import sys, time; import torch
from arena import *; from azg import AZGNet; from xsolve import XSolve; from closed import *; import core
net = AZGNet(); raw = PolicyPlayer(net, "64MB net, raw policy"); mc = MCTSPlayer(net, 50, "64MB net + 50-sim MCTS")
f = core.load(os.path.join(ROOT, "runs/core/field_s0.pt")); core.DEV = "cpu"; cpu = f.to("cpu"); torch.set_num_threads(4); v = core.CoreValue(cpu)
leaf = lambda P, O: 2 * np.arctanh(np.clip(v(P, O).astype(float), -1 + 1e-7, 1 - 1e-7))
class OneAtATime(Player):
    """Core under X: deepest finished depth inside the time limit, CPU only."""
    def __init__(self, limit, name): self.limit, self.name, self.times, self.depths = limit, name, [], []
    def moves(self, P, O, game):
        out = np.empty(len(P), np.int8)
        for i in range(len(P)):
            t0 = time.time(); p, o = P[i:i+1].copy(), O[i:i+1].copy(); last = 0
            for d in range(1, 12):
                t = time.time(); out[i] = XPlayer(d, leaf, "").moves(p, o, None)[0]; last = time.time() - t; used = time.time() - t0
                if used + 8 * last > self.limit: break
            self.times.append(time.time() - t0); self.depths.append(d)
        return out
class Clocked(Player):
    def __init__(self, sims): self.p, self.name, self.times = XSolve(sims), f"equation solved, {sims} games", []
    def moves(self, P, O, game):
        out = np.empty(len(P), np.int8)
        for i in range(len(P)): t = time.time(); out[i] = self.p.moves(P[i:i+1].copy(), O[i:i+1].copy(), None)[0]; self.times.append(time.time() - t)
        return out
for me in (OneAtATime(0.04, "3224-weight core under X, 0.04 s"), Clocked(5000)):
    for op in (raw, mc):
        me.times.clear(); s, h, info = match(me, op, 25, seed=9201); w, d, l = (round(50 * info[k]) for k in ("win", "draw", "loss")); p = min(max(s, .01), .99)
        print(f"    {50*s:.1f} / 50   W {w} D {d} L {l}   Elo {400*np.log10(p/(1-p)):+.0f}   time per move: median {1e3*np.median(me.times):.1f} ms, 95th percentile {1e3*np.quantile(me.times, .95):.1f} ms, longest {1e3*max(me.times):.0f} ms" + (f", depth {np.mean(me.depths):.1f}" if hasattr(me, "depths") else ""), flush=True)

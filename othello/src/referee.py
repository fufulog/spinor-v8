"""Move referee: how many discs does a player's chosen move give away, according to Edax?

6,000 positions from mixed-strength games, every legal move scored. Half is for development, half is a
holdout. Nothing is trained on these scores; they only rank formulas quickly before real matches."""
import os, sys, time
import numpy as np
import arena
from arena import *
from check_edax import score as edax_score
FILE = os.path.join(ROOT, "runs/referee.npz"); MATCH = os.path.join(ROOT, "runs/referee_match.npz")

def build(n=6000, level=8, seed=2026, strong=False):
    from azg import AZGNet
    rng = np.random.default_rng(seed); net = AZGNet()
    movers = [PolicyPlayer(net, "raw"), Negamax(3, "squares"), Negamax(2, "mobility"), Negamax(1, "discs"), RandomPlayer(5)]
    kind = rng.integers(0, 60, (n, 2)) % len(movers)
    if strong: movers = [MCTSPlayer(net, 50, ""), Negamax(5, "mobility"), Conductance(6), PolicyPlayer(net, ""), RandomPlayer(5)]; movers[0].reset(n); kind = kind % 4
    P, O = random_positions(n, 8 if strong else 4, seed); stop = rng.integers(8, 54, n)
    ply = np.full(n, 8 if strong else 4); keepP, keepO = np.zeros(n, np.uint64), np.zeros(n, np.uint64); live = np.arange(n)
    while len(live):
        m = mobility(P[live], O[live])
        ready = (ply[live] >= stop[live]) & (np.bitwise_count(m) >= 2)
        keepP[live[ready]], keepO[live[ready]] = P[live[ready]], O[live[ready]]
        live = live[~ready]; m = m[~ready]
        over = (m == 0) & (mobility(O[live], P[live]) == 0); live = live[~over]; m = m[~over]
        mv = np.full(len(live), PASS, np.int8); who = kind[live, ply[live] % 2]
        for k, pl in enumerate(movers):
            i = np.flatnonzero((who == k) & (m != 0))
            if len(i): mv[i] = pl.moves(P[live[i]], O[live[i]], live[i])
        i = np.flatnonzero((rng.random(len(live)) < (0.0 if strong else 0.1)) & (m != 0))
        if len(i): mv[i] = movers[-1].moves(P[live[i]], O[live[i]], live[i])
        P[live], O[live] = apply(P[live].copy(), O[live].copy(), mv); ply[live] += 1
    ok = (keepP | keepO) != 0; P, O = keepP[ok], keepO[ok]
    _, u = np.unique(np.stack([P, O], 1), axis=0, return_index=True); u = np.sort(u); P, O = P[u], O[u]
    off, cP, cO, mv = children(P, O); t = time.time(); s, _ = edax_score(cP, cO, level)
    np.savez_compressed(MATCH if strong else FILE, P=P, O=O, off=off, mv=mv, score=-s, level=level)
    print(len(P), "positions", len(mv), "moves scored at level", level, "in %.0fs" % (time.time() - t))

def win_prob(score): return 1 / (1 + np.exp(-score / 5.0))  # a 5-disc edge at level 8 is worth about 73%

class Referee:
    def __init__(self, part="dev", file=None):
        d = np.load(file or MATCH); n = len(d["P"]); sel = np.arange(n) % 2 == (0 if part == "dev" else 1)
        self.P, self.O = d["P"][sel], d["O"][sel]; off = d["off"]
        self.rows = [slice(off[i], off[i + 1]) for i in np.flatnonzero(sel)]; self.mv, self.sc = d["mv"], d["score"].astype(float)
        self.disc = popcount(self.P | self.O); self.idx = np.concatenate([np.arange(r.start, r.stop) for r in self.rows])
        self.start = np.concatenate([[0], np.cumsum([r.stop - r.start for r in self.rows])])
        self.cP, self.cO = np.concatenate([[0], []]), None
        o2, self.cP, self.cO, m2 = children(self.P, self.O); assert (o2 == self.start).all() and (m2 == self.mv[self.idx]).all()
        self.s = self.sc[self.idx]; self.best = np.maximum.reduceat(self.s, self.start[:-1])
    def loss_of_moves(self, chosen):
        got = np.array([self.sc[r][self.mv[r] == chosen[i]][0] for i, r in enumerate(self.rows)])
        self.wl = win_prob(self.best) - win_prob(got); return self.best - got
    def player(self, pl): pl.reset(len(self.P)); return self.loss_of_moves(pl.moves(self.P.copy(), self.O.copy(), np.arange(len(self.P))))
    def values(self, q):
        """q: one number per child, bigger = better for the player choosing. Ties share their loss."""
        top = np.maximum.reduceat(q, self.start[:-1]); tie = q >= np.repeat(top, np.diff(self.start)) - 1e-12
        k = np.add.reduceat(tie.astype(float), self.start[:-1])
        self.wl = win_prob(self.best) - np.add.reduceat(win_prob(self.s) * tie, self.start[:-1]) / k
        return self.best - np.add.reduceat(self.s * tie, self.start[:-1]) / k
    def line(self, name, loss, extra=""):
        a, b, c = (loss[(self.disc >= lo) & (self.disc < hi)].mean() for lo, hi in ((0, 28), (28, 44), (44, 65)))
        print(f"{name:44s} loss {loss.mean():5.2f} ±{1.96*loss.std()/np.sqrt(len(loss)):.2f}  win% lost {100*self.wl.mean():5.2f}  best-move {100*(loss < .5).mean():4.1f}%  early {a:5.2f} mid {b:5.2f} late {c:5.2f} {extra}", flush=True)
        return loss.mean()

if __name__ == "__main__":
    if not os.path.exists(FILE): build()
    if not os.path.exists(MATCH): build(strong=True)
    from azg import AZGNet
    R = Referee(); net = AZGNet(); print(len(R.P), "development positions")
    R.line("random move", R.values(np.zeros(len(R.s))))
    R.line("64MB net, raw policy", R.player(PolicyPlayer(net, "")))
    R.line("64MB net, 1-ply value", R.player(ValuePlayer(net.value, "")))
    R.line("64MB net + 50-sim MCTS", R.player(MCTSPlayer(net, 50, "")))
    for d in (1, 2, 3, 4, 6):
        for leaf in ("discs", "mobility", "squares"): R.line(f"minimax d{d} {leaf}", R.player(Negamax(d, leaf)))
    for d in range(2, 9): R.line(f"X = sum 1/X', depth {d}", R.player(Conductance(d)))

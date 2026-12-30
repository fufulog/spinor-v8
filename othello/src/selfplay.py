"""Self-play TD(lambda) training of a LoopNet value function. No teacher, no engine, no book.

Play is greedy on the value of the position after each move, with a few random opening plies and a
small rate of random moves. Every position is then trained toward its lambda-return."""
import argparse, json, os, time
import numpy as np, torch
import arena
from arena import START_P, START_O, children, mobility, popcount, ROOT
from loopnet import LoopNet, bit_planes
from bulknet import BulkNet

DEV = "cuda"
AMP = lambda: torch.autocast("cuda", dtype=torch.bfloat16)

class NetValue:
    """Batched value function for arena players, at any loop count."""
    def __init__(self, net, n, batch=8192): self.net, self.n, self.batch, self.evals = net, n, batch, 0
    @torch.inference_mode()
    def __call__(self, P, O):
        self.evals += len(P); out = []
        with AMP():
            for i in range(0, len(P), self.batch):
                out.append(self.net(bit_planes(P[i:i+self.batch], O[i:i+self.batch], DEV), self.n).float())
        return torch.cat(out).cpu().numpy() if out else np.empty(0, np.float32)
    @torch.inference_mode()
    def every(self, P, O):
        out = []
        with AMP():
            for i in range(0, len(P), self.batch):
                out.append(self.net(bit_planes(P[i:i+self.batch], O[i:i+self.batch], DEV), self.n, every=True).float())
        return torch.cat(out, 1).cpu().numpy()

def play_games(net, games, n, rng, eps, open_max, lam, bellman=False):
    """Self-play. Returns positions and targets (T,) or, for the bellman schedule, (n, T)."""
    P, O = np.full(games, START_P, np.uint64), np.full(games, START_O, np.uint64)
    opening = rng.integers(0, open_max + 1, games); vf = NetValue(net, n)
    hist = []; live = np.arange(games)
    ply = 0
    while len(live):
        p, o = P[live], O[live]
        off, cP, cO, mv = children(p, o); cnt = np.diff(off)
        alive = cnt > 0
        if not alive.all():
            live = live[alive]
            if len(live) == 0: break
            p, o = P[live], O[live]; off = np.concatenate([[0], np.cumsum(cnt[alive])]).astype(np.int32); cnt = np.diff(off)
        vs = vf.every(cP, cO) if bellman else vf(cP, cO)[None]
        done = (mobility(cP, cO) == 0) & (mobility(cO, cP) == 0)
        if done.any(): vs[:, done] = np.sign(popcount(cP[done]) - popcount(cO[done]))
        q = -vs[-1]
        best = np.maximum.reduceat(q, off[:-1])
        jitter = q + 1e-6 * rng.random(len(q)); jb = np.maximum.reduceat(jitter, off[:-1])
        greedy = np.flatnonzero(jitter == np.repeat(jb, cnt)); g = greedy[np.searchsorted(greedy, off[:-1])]
        explore = (ply < opening[live]) | (rng.random(len(live)) < eps)
        pick = np.where(explore, off[:-1] + (rng.random(len(live)) * cnt).astype(int), g)
        offpolicy = q[pick] < best - 1e-9
        backs = np.stack([np.maximum.reduceat(-v, off[:-1]) for v in vs]) if bellman else None
        hist.append((live.copy(), p.copy(), o.copy(), best, q[pick], offpolicy, done[pick], backs))
        P[live], O[live] = cP[pick], cO[pick]
        ply += 1
    ret = np.zeros(games, np.float32); out = []
    for live, p, o, best, qpick, offp, fin, backs in reversed(hist):
        # qpick already equals the exact result when the chosen move ends the game.
        follow = np.where(fin, qpick, -lam * ret[live] + (1 - lam) * qpick)
        tgt = np.where(offp, best, follow).astype(np.float32)
        ret[live] = tgt
        out.append((p, o, tgt, backs))
    Ps, Os = np.concatenate([a[0] for a in out]), np.concatenate([a[1] for a in out]); T = np.concatenate([a[2] for a in out])
    if bellman:  # loop 1 is anchored to the game; loop t+1 is trained to be a one-move backup of loop t
        B = np.concatenate([a[3] for a in out], 1)
        T = np.concatenate([T[None], B[:-1]], 0)
    return Ps, Os, T

def symmetrise(s):
    r = np.random.randint(8)
    s = torch.rot90(s, r & 3, (2, 3))
    return s.flip(3) if r & 4 else s

def loops_for(schedule, frac, n):
    if schedule == "grow": return min(n, 1 + int(frac * 1.5 * n))
    return n

def train(name, algebra="real", mult=60, n=3, schedule="fixed", gate=0.5, phi="relu", games=4096, total=200_000, lr=2e-3, batch=2048,
          lam=0.8, eps=0.05, open_max=10, seed=0, evals=6, learn_gate=False, probe=None, out="runs", minutes=None, verbose=True, bulk="", m=18, h=18, epochs=1):
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed)
    cfg = dict(bulk=bulk, m=m, h=h, gate=gate, phi=phi) if bulk else dict(algebra=algebra, mult=mult, gate=gate, phi=phi, learn_gate=learn_gate)
    net = make_net(cfg).to(DEV).to(memory_format=torch.channels_last); weights = net.params(); bulk_w = getattr(net, "bulk_params", lambda: None)()
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.99)); os.makedirs(os.path.join(ROOT, out), exist_ok=True)
    log = open(os.path.join(ROOT, out, name + ".jsonl"), "w"); t0 = time.time(); played = 0; tplay = ttrain = 0.0; it = 0
    marks = [total * (i + 1) / evals for i in range(evals)]
    while played < total and (minutes is None or time.time() - t0 < 60 * minutes):
        frac = played / total; nn_ = loops_for(schedule, frac, n)
        for g in opt.param_groups: g["lr"] = lr * min(1.0, (it + 1) / 5) * (1 - 0.95 * frac)
        t = time.time(); P, O, T = play_games(net, games, nn_, rng, eps, open_max, lam, schedule == "bellman"); tplay += time.time() - t; t = time.time()
        order = np.concatenate([rng.permutation(len(P)) for _ in range(epochs)]); losses = []
        for i in range(0, len(order) - batch + 1, batch):
            j = order[i:i+batch]; s = symmetrise(bit_planes(P[j], O[j], DEV)); y = torch.from_numpy(T[..., j]).to(DEV)
            with AMP():
                v = net(s, nn_, every=schedule in ("anytime", "bellman"))
            loss = ((v.float() - y) ** 2).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); losses.append(loss.detach())
        ttrain += time.time() - t; played += games; it += 1
        if marks and played >= marks[0]:
            marks.pop(0); rec = dict(name=name, weights=weights, bulk=bulk_w, games=played, minutes=round((time.time() - t0) / 60, 2), loss=round(torch.stack(losses).mean().item(), 4), n=nn_, play_s=round(tplay, 1), train_s=round(ttrain, 1))
            if probe: rec.update(probe(net, nn_))
            log.write(json.dumps(rec) + "\n"); log.flush()
            torch.save(dict(state=net.state_dict(), cfg=net.cfg, n=n, name=name, games=played), os.path.join(ROOT, out, name + ".pt"))
            if verbose: print(json.dumps(rec), flush=True)
    torch.save(dict(state=net.state_dict(), cfg=net.cfg, n=n, name=name, games=played), os.path.join(ROOT, out, name + ".pt")); log.close()
    return net

def make_net(cfg): return BulkNet(**cfg) if "bulk" in cfg else LoopNet(**cfg)

def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True); net = make_net(d["cfg"]); net.load_state_dict(d["state"]); return net.to(DEV).eval()

def quick_probe():
    from azg import AZGNet
    giant = AZGNet(); raw = arena.PolicyPlayer(giant, "giant raw"); sq = arena.Negamax(3, "squares")
    def probe(net, n):
        me = arena.ValuePlayer(NetValue(net, n), "net")
        a = arena.match(me, raw, 200, seed=11, verbose=False)[0]; b = arena.match(me, sq, 200, seed=12, verbose=False)[0]
        return dict(vs_giant_raw=round(100 * a, 1), vs_mm3_squares=round(100 * b, 1))
    return probe

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name")
    for k, v in dict(algebra="real", mult=60, n=3, schedule="fixed", gate=0.5, phi="relu", games=4096, total=200_000, lr=2e-3, batch=2048, lam=0.8, eps=0.05, open_max=10, seed=0, evals=6, out="runs", bulk="", m=18, h=18, epochs=1).items():
        ap.add_argument("--" + k, type=type(v), default=v)
    a = vars(ap.parse_args()); train(probe=quick_probe(), **a)

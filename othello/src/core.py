"""Boundary core: under 4,000 learned weights that read the closed-form solution. The inside (the density flowing
forward to the end of the game, the value flowing back) has no weights. Learned by self-play only."""
import argparse, ctypes, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import arena
from arena import START_P, START_O, children, mobility, popcount, ROOT, u64p, f32p
from scf_py import sl
sl8 = ctypes.CDLL(os.path.join(arena.HERE, "libscf8.so"))
DEV = "cuda"; FC, FS = 8, 5
def features(P, O, field=True):
    if not field:                                  # control: discs, legal moves and phase, no solver
        bits = lambda b: np.unpackbits(b.view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").astype(np.float32)
        e = 64 - popcount(P | O); z = np.zeros(len(P), np.float32); return np.stack([bits(P), bits(O), bits(mobility(P, O))] + [np.zeros((len(P), 64), np.float32)] * 5, -1), np.stack([z, z, z, e / 64, e % 2], -1).astype(np.float32)
    sq, sc = np.empty((len(P), 64, FC), np.float32), np.empty((len(P), FS), np.float32)
    sl8.scf8_features(len(P), u64p(P), u64p(O), f32p(sq), f32p(sc)); return sq, sc
CLASS = np.array([[0, 1, 2, 3], [1, 4, 5, 6], [2, 5, 7, 8], [3, 6, 8, 9]])      # the ten kinds of square under the board's symmetry
CLASS = np.block([[CLASS, CLASS[:, ::-1]], [CLASS[::-1], CLASS[::-1, ::-1]]]).reshape(-1).copy()
class SymConv(nn.Module):
    """3x3 filter with one weight each for centre, side and corner neighbours: exactly symmetric."""
    def __init__(self, i, o): super().__init__(); self.w = nn.Parameter(torch.randn(3, o, i) / i ** .5 * torch.tensor([1., .5, .5])[:, None, None]); self.b = nn.Parameter(torch.zeros(o))
    def forward(self, x):
        c, s, d = self.w; k = torch.stack([torch.stack([d, s, d], -1), torch.stack([s, c, s], -1), torch.stack([d, s, d], -1)], -2); return F.conv2d(x, k, self.b, padding=1)
class Core(nn.Module):
    """V = F + correction. use: 'field' reads the closed-form solution, 'board' only the discs, legal moves and phase."""
    def __init__(self, width=24, use="field"):
        super().__init__(); self.cfg = dict(width=width, use=use); self.use = use; n = (FC if use == "field" else 3) + 2
        self.a, self.b = SymConv(n, width), SymConv(width, width); self.place = nn.Parameter(torch.zeros(10, width)); self.read = nn.Parameter(torch.zeros(2, 10, width)); self.mix = nn.Parameter(torch.zeros(2, 4))
        self.register_buffer("cls", torch.from_numpy(CLASS), persistent=False)
    def weights(self): return sum(p.numel() for p in self.parameters())
    def forward(self, sq, sc):
        B = len(sq); ph = sc[:, 3:5]
        x = sq if self.use == "field" else sq[..., :3]
        x = torch.cat([x, ph[:, None].expand(B, 64, 2)], -1).transpose(1, 2).reshape(B, -1, 8, 8)
        h = F.relu(self.a(x) + self.place[self.cls].T.reshape(1, -1, 8, 8)); h = h + F.relu(self.b(h))
        w = self.read[:, self.cls]; per = torch.einsum("bcx,pxc->bp", h.flatten(2), w) / 8; v = per[:, 0] + per[:, 1] * ph[:, 0]
        if self.use == "field": s = torch.stack([sc[:, 0], sc[:, 1], sc[:, 2], torch.ones_like(sc[:, 0])], 1).clamp(-12, 12); m = self.mix[0] + ph[:, :1] * self.mix[1]; m = m + m.new_tensor([0, 1., 0, 0]); v = v + (m * s).sum(1)
        return v                                                                             # log-odds of winning for the side to move
class CoreValue:
    def __init__(self, net): self.net = net; self.keep = None
    @torch.inference_mode()
    def __call__(self, P, O):
        if not len(P): return np.empty(0, np.float32)
        sq, sc = features(P, O, self.net.use == 'field'); self.keep = (sq, sc); out = [self.net(torch.from_numpy(sq[i:i+16384]).to(DEV), torch.from_numpy(sc[i:i+16384]).to(DEV)) for i in range(0, len(P), 16384)]
        return torch.tanh(torch.cat(out) / 2).cpu().numpy()
def play_games(net, games, rng, eps, open_max, lam):
    P, O = np.full(games, START_P, np.uint64), np.full(games, START_O, np.uint64); opening = rng.integers(0, open_max + 1, games); vf = CoreValue(net); hist = []; live = np.arange(games); ply = 0
    prev = None
    while len(live):
        p, o = P[live], O[live]; off, cP, cO, mv = children(p, o); cnt = np.diff(off); alive = cnt > 0
        if not alive.all():
            live = live[alive]
            if not len(live): break
            p, o = P[live], O[live]; off = np.concatenate([[0], np.cumsum(cnt[alive])]).astype(np.int32); cnt = np.diff(off)
        v = vf(cP, cO).copy(); sq, sc = vf.keep; done = (mobility(cP, cO) == 0) & (mobility(cO, cP) == 0)
        if done.any(): v[done] = np.sign(popcount(cP[done]) - popcount(cO[done]))
        q = -v; best = np.maximum.reduceat(q, off[:-1]); jit = q + 1e-6 * rng.random(len(q)); g = np.flatnonzero(jit == np.repeat(np.maximum.reduceat(jit, off[:-1]), cnt)); g = g[np.searchsorted(g, off[:-1])]
        explore = (ply < opening[live]) | (rng.random(len(live)) < eps); pick = np.where(explore, off[:-1] + (rng.random(len(live)) * cnt).astype(int), g)
        # The position reached is trained; its target is the value found one move later.
        hist.append((live.copy(), best, q[pick], q[pick] < best - 1e-9, done[pick], sq[pick].astype(np.float16), sc[pick])); P[live], O[live] = cP[pick], cO[pick]; ply += 1
    ret = np.zeros(games, np.float32); X, S, T = [], [], []; pending = np.zeros(games, bool)
    for live, best, qp, offp, fin, sq, sc in reversed(hist):
        ok = pending[live]                                                                   # ret[live] = lambda-return of the reached position, for its side to move
        X.append(sq[ok]); S.append(sc[ok]); T.append(ret[live][ok].copy())
        follow = np.where(fin, qp, -lam * ret[live] + (1 - lam) * qp); ret[live] = np.where(offp, best, follow); pending[live] = True
    return np.concatenate(X), np.concatenate(S), np.concatenate(T).astype(np.float32)
def probe(net):
    from azg import AZGNet
    global _g
    if "_g" not in globals(): _g = AZGNet()
    me = arena.ValuePlayer(CoreValue(net), "core"); a = arena.match(me, arena.PolicyPlayer(_g, "raw"), 200, seed=11, verbose=False)[0]; b = arena.match(me, arena.MCTSPlayer(_g, 50, "mcts"), 200, seed=12, verbose=False)[0]
    return dict(vs_giant_raw=round(100 * a, 1), vs_giant_mcts50=round(100 * b, 1))
def train(name, use="field", width=24, games=2048, total=200_000, lr=5e-3, batch=2048, lam=0.8, eps=0.05, open_max=10, seed=0, evals=8, out="runs/core"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Core(width, use).to(DEV); opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(.9, .99)); os.makedirs(os.path.join(ROOT, out), exist_ok=True)
    log = open(os.path.join(ROOT, out, name + ".jsonl"), "w"); t0 = time.time(); played = it = 0; marks = [0] + [total * (i + 1) / evals for i in range(evals)]; losses = [torch.zeros(1)]
    while True:
        if marks and played >= marks[0]:
            marks.pop(0); rec = dict(name=name, outer=net.weights(), bulk=0, games=played, minutes=round((time.time() - t0) / 60, 2), loss=round(torch.stack(losses).mean().item(), 4)); rec.update(probe(net)); log.write(json.dumps(rec) + "\n"); log.flush(); print(json.dumps(rec), flush=True)
            torch.save(dict(state=net.state_dict(), cfg=net.cfg, games=played), os.path.join(ROOT, out, name + ".pt"))
        if played >= total: break
        frac = played / total
        for g in opt.param_groups: g["lr"] = lr * min(1, (it + 1) / 5) * (1 - .95 * frac)
        X, S, T = play_games(net, games, rng, eps, open_max, lam); X, S, Y = torch.from_numpy(X).to(DEV), torch.from_numpy(S).to(DEV), torch.from_numpy((T + 1) / 2).to(DEV); order = torch.randperm(len(X), device=DEV); losses = []
        for i in range(0, len(order) - batch + 1, batch):
            j = order[i:i+batch]; loss = F.binary_cross_entropy_with_logits(net(X[j].float(), S[j]), Y[j]); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); losses.append(loss.detach()[None])
        played += games; it += 1
    return net
def load(path): d = torch.load(path, map_location="cpu", weights_only=True); n = Core(**d["cfg"]); n.load_state_dict(d["state"]); return n.to(DEV).eval()
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("name")
    for k, v in dict(use="field", width=24, games=2048, total=200_000, lr=5e-3, batch=2048, lam=0.8, eps=0.05, open_max=10, seed=0, evals=8, out="runs/core").items(): ap.add_argument("--" + k, type=type(v), default=v)
    train(**vars(ap.parse_args()))

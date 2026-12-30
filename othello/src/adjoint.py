"""Forward and backward loop for the posted action, on Othello.

    S = int_0^K < psi~, d_t psi - L(psi; s) > dt - F_out(psi(K))

    delta psi~ : psi_{t+1} = psi_t + h L(psi_t)                       forward
    delta psi  : a_t = a_{t+1} + h (dL/dpsi_t)^T a_{t+1},  a_K = -dF/dpsi_K    backward
    delta theta: dF/dtheta = -sum_t h (dL/dtheta)^T a_{t+1}

`adjoint_grads` is that backward pass written out; `check` compares it with autograd.
F_link (wiring that grows and prunes) is not modelled here.

Candidates for L (one set of weights, used at every step):
    euler   L = K2 phi(K1 psi + U s)                                  ordinary tied residual block
    ham     dq = K1^T phi(K1 p + U s),  dp = -K2^T phi(K2 q + W s)    antisymmetric, stepped leapfrog
    rays    euler, plus a non-local term mixing sums along the board's lines
    spin    Landau-Lifshitz-Gilbert field: C/3 unit 3-vectors per square, dS = -S x H - a S x (S x H), H local + along lines
    spin0   spin with the precession term removed (damping only)
    plain   control: the same size of network with no loop (different weights in every layer)
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import arena
from arena import ROOT, mobility

DEV = "cuda"; OUT = os.path.join(ROOT, "runs/adjoint"); ARMS = ("euler", "ham", "rays", "spin", "spin0", "plain")

def ray_matrices():
    """Two 64x64 operators (straight, diagonal): weighted sum over the squares along each line."""
    M = torch.zeros(2, 64, 64)
    for r in range(8):
        for c in range(8):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if not (dr or dc): continue
                    for k in range(1, 8):
                        y, x = r + k * dr, c + k * dc
                        if 0 <= y < 8 and 0 <= x < 8: M[int(dr != 0 and dc != 0), r * 8 + c, y * 8 + x] = 1 / k
    return M / 3

class Loop(nn.Module):
    def __init__(self, kind, C):
        super().__init__(); self.kind, self.C = kind, C
        conv = lambda i, o, k=3: nn.Conv2d(i, o, k, padding=k // 2)
        self.enc = conv(5, C)
        if kind in ("euler", "rays"): self.a, self.b, self.u = conv(C, C), conv(C, C), conv(5, C, 1)
        if kind == "rays": self.mix = conv(2 * C, C, 1); self.register_buffer("M", ray_matrices())
        if kind == "ham": self.a, self.b, self.u, self.w = conv(C // 2, C), conv(C // 2, C), conv(5, C, 1), conv(5, C, 1)
        if kind in ("spin", "spin0"):
            self.a, self.u, self.mix = conv(C, C), conv(5, C, 1), conv(2 * C, C, 1)
            self.alpha = nn.Parameter(torch.zeros(C // 3)); self.register_buffer("M", ray_matrices())
        if kind == "plain": self.layers = nn.ModuleList([conv(C, C) for _ in range(8)])
        self.squeeze, self.head = conv(C, 4, 1), nn.Linear(256, 1)
        with torch.no_grad(): self.head.weight *= 0.1

    def L(self, x, s):
        z = self.a(x) + self.u(s)
        y = self.b(F.silu(z))
        if self.kind == "rays":
            y = y + self.lines(x)
        return F.silu(y) - 0.5 * x                                  # leak keeps longer loops bounded

    def lines(self, x):
        n, C = x.shape[:2]; f = x.reshape(n, C, 64); M = self.M.to(f.dtype)
        return self.mix(torch.cat([f @ M[0].T, f @ M[1].T], 1).view(n, 2 * C, 8, 8))

    def unit(self, x): return F.normalize(x.float().unflatten(1, (-1, 3)), dim=2).flatten(1, 2).to(x.dtype)

    def init(self, s):
        x = F.silu(self.enc(s))
        return self.unit(x) if self.kind.startswith("spin") else x

    def step(self, x, s, h):
        if self.kind.startswith("spin"):
            S = x.float().unflatten(1, (-1, 3)); H = (self.a(x) + self.u(s) + self.lines(x)).float().unflatten(1, (-1, 3))
            SH = torch.linalg.cross(S, H, dim=2)
            dS = -F.softplus(self.alpha)[None, :, None, None, None] * torch.linalg.cross(S, SH, dim=2)
            if self.kind == "spin": dS = dS - SH
            return self.unit((S + h * dS).flatten(1, 2))
        if self.kind != "ham": return x + h * self.L(x, s)
        q, p = x.chunk(2, 1)
        T = lambda conv, inp, cond: F.conv_transpose2d(F.silu(conv(inp) + cond), conv.weight, padding=1)
        q = q + h * T(self.a, p, self.u(s)); p = p - h * T(self.b, q, self.w(s))
        return torch.cat([q, p], 1)

    def out(self, x): return torch.tanh(self.head(F.silu(self.squeeze(x)).flatten(1)))[:, 0]

    def forward(self, s, K=4, h=None):
        x = self.init(s)
        if self.kind == "plain":
            for i in range(0, 8, 2): x = x + self.layers[i + 1](F.silu(self.layers[i](x)))
            return self.out(x)
        h = 4 / K if h is None else h
        for _ in range(K): x = self.step(x, s, h)
        return self.out(x)

def adjoint_grads(net, s, y, K=4):
    """The stationary equations of the action, one vector-Jacobian product per step."""
    params = [p for p in net.parameters()]; h = 4 / K; grads = [torch.zeros_like(p) for p in params]
    def add(gs):
        for g, d in zip(grads, gs):
            if d is not None: g += d
    with torch.no_grad():
        states = [net.init(s)]
        for _ in range(K): states.append(net.step(states[-1], s, h))
    x = states[-1].detach().requires_grad_()
    d = torch.autograd.grad(((net.out(x) - y) ** 2).mean(), [x, *params], allow_unused=True); a = d[0]; add(d[1:])
    for t in reversed(range(K)):
        x = states[t].detach().requires_grad_()
        d = torch.autograd.grad(net.step(x, s, h), [x, *params], grad_outputs=a, allow_unused=True); a = d[0]; add(d[1:])
    x = net.init(s); add(torch.autograd.grad(x, params, grad_outputs=a, allow_unused=True))
    return grads

SHIFT = torch.arange(64)
def planes(P, O, MP, MO):
    """(n,5,8,8): own, other, empty, my moves, their moves. Inputs are int64 tensors on the device."""
    sh = SHIFT.to(P.device); u = lambda b: ((b[:, None] >> sh) & 1).float()
    p, o = u(P), u(O)
    return torch.stack([p, o, 1 - p - o, u(MP), u(MO)], 1).view(-1, 5, 8, 8)

def symmetrise(s):
    r = np.random.randint(8); s = torch.rot90(s, r & 3, (2, 3)); return s.flip(3) if r & 4 else s

def bits(P, O):
    return [torch.from_numpy(a.astype(np.int64)).to(DEV) for a in (P, O, mobility(P, O), mobility(O, P))]

def data(name):
    d = np.load(os.path.join(OUT, name + ".npz"))
    return bits(d["P"], d["O"]), torch.from_numpy(np.tanh(d["V"] / 14).astype(np.float32)).to(DEV), torch.from_numpy(d["V"]).to(DEV)

@torch.inference_mode()
def test(net, T, K):
    B, y, V = T; v = torch.cat([net(planes(*[b[i:i + 2048] for b in B]), K) for i in range(0, len(y), 2048)])
    decided = V.abs() > 1
    return float(((v - y) ** 2).mean()), float((torch.sign(v[decided]) == torch.sign(V[decided])).float().mean())

def width(kind, budget=32768):
    size = lambda C: sum(p.numel() for p in Loop(kind, C).parameters())
    return max(C for C in range(4, 129, 2) if (C % 3 == 0 or not kind.startswith("spin")) and size(C) <= budget)

def train(kind, seed=0, steps=16000, batch=1024, K=4, budget=32768):
    torch.manual_seed(seed); np.random.seed(seed)
    B, y, _ = data("train"); T = data("test"); n = len(y)
    net = Loop(kind, width(kind, budget)).to(DEV); weights = sum(p.numel() for p in net.parameters())
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps, pct_start=0.05)
    t0 = time.time()
    for it in range(steps):
        i = torch.randint(0, n, (batch,), device=DEV)
        s = symmetrise(planes(*[b[i] for b in B]))
        with torch.autocast("cuda", dtype=torch.bfloat16): v = net(s, K)
        loss = ((v.float() - y[i]) ** 2).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    mse, sign = test(net, T, K)
    rec = dict(arm=kind, seed=seed, C=net.C, weights=weights, steps=steps, minutes=round((time.time() - t0) / 60, 2), mse=round(mse, 4), sign=round(100 * sign, 2))
    if kind != "plain": rec["by_K"] = {k: round(test(net, T, k)[0], 4) for k in (1, 2, 3, 4, 5, 6, 8, 12, 16)}
    torch.save(dict(state=net.state_dict(), kind=kind, C=net.C), os.path.join(OUT, f"{kind}_{seed}.pt"))
    print(json.dumps(rec), flush=True)
    with open(os.path.join(OUT, "results.jsonl"), "a") as f: f.write(json.dumps(rec) + "\n")

def check():
    torch.manual_seed(0)
    s = torch.randint(0, 2, (16, 5, 8, 8)).double().to(DEV); y = torch.rand(16).double().to(DEV)
    for kind in ARMS[:-1]:
        net = Loop(kind, width(kind)).double().to(DEV)
        ((net(s, 4) - y) ** 2).mean().backward()
        worst = max(float((g - p.grad).abs().max()) for g, p in zip(adjoint_grads(net, s, y, 4), net.parameters()))
        print(f"{kind:6s} C={net.C:3d} weights {sum(p.numel() for p in net.parameters())}  adjoint vs autograd, largest gradient difference {worst:.1e}")
    print(f"plain  C={width('plain')} weights {sum(p.numel() for p in Loop('plain', width('plain')).parameters())}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("what", choices=["check", "train"]); ap.add_argument("--arms", nargs="+", default=list(ARMS)); ap.add_argument("--seeds", type=int, default=2); ap.add_argument("--steps", type=int, default=16000)
    a = ap.parse_args()
    if a.what == "check": check()
    else:
        for seed in range(a.seeds):
            for kind in a.arms: train(kind, seed, a.steps)

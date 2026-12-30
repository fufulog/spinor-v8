"""Phase test: does it matter that units hear each other's complex signal, or only each other's direction?

Each unit is a unit spinor psi in C^2 (4 real planes). Both arms: psi <- normalize(psi + h (M + (b . sigma) psi)),
with the local field b built from the board and from the unit's own direction n = psi^dag sigma psi.
    wave    message M = complex-linear coupling of the neighbours' psi (local 3x3 + along board lines): signals interfere
    wave0   message M = real coupling of the neighbours' (n, 1): no phase is ever passed between units
Nets go to runs/adjoint/wave/. `python adj_wave.py check|run`.
"""
import json, os, sys
import torch, torch.nn as nn, torch.nn.functional as F
import adjoint as A
from arena import match
from edax_player import Edax

conv = lambda i, o, k=3, bias=True: nn.Conv2d(i, o, k, padding=k // 2, bias=bias)

def direction(a, b):
    """n for spinors (a, b), each (batch, units, 8, 8) complex; returns 3 real tensors."""
    ab = a.conj() * b
    return 2 * ab.real, 2 * ab.imag, a.abs() ** 2 - b.abs() ** 2

class Wave(A.Loop):
    def __init__(self, kind, C):
        nn.Module.__init__(self); self.kind, self.C = kind, C; N = C // 4
        self.enc, self.u, self.v = conv(5, C), conv(5, 3 * N, 1), conv(3 * N, 3 * N, 1)
        if kind == "wave": self.a = nn.ModuleList([conv(2 * N, 2 * N, bias=False) for _ in range(2)]); self.mix = nn.ModuleList([conv(4 * N, 2 * N, 1, False) for _ in range(2)])   # a bias would be a fixed phase reference
        else: self.a, self.mix = conv(C, C), conv(2 * C, C, 1)
        self.register_buffer("M", A.ray_matrices())
        self.squeeze, self.head = conv(C, 4, 1), nn.Linear(256, 1)
        with torch.no_grad(): self.head.weight *= 0.1

    def unit(self, x): return F.normalize(x.float().unflatten(1, (-1, 4)), dim=2).flatten(1, 2)

    def init(self, s): return self.unit(self.enc(s))

    def along(self, x):
        n, C = x.shape[:2]; f = x.reshape(n, C, 64).float()
        return torch.cat([f @ self.M[0].T, f @ self.M[1].T], 1).view(n, 2 * C, 8, 8)

    def step(self, x, s, h):
        re_a, im_a, re_b, im_b = x.float().unflatten(1, (-1, 4)).unbind(2)
        a, b = torch.complex(re_a, im_a), torch.complex(re_b, im_b)
        n = direction(a, b)
        fx, fy, fz = (self.u(s) + self.v(torch.cat(n, 1).to(x.dtype))).float().chunk(3, 1)
        if self.kind == "wave":
            re, im = torch.cat([re_a, re_b], 1), torch.cat([im_a, im_b], 1)
            both = lambda pair, r, i: torch.complex((pair[0](r) - pair[1](i)).float(), (pair[0](i) + pair[1](r)).float())
            ma, mb = (both(self.a, re, im) + both(self.mix, self.along(re), self.along(im))).chunk(2, 1)
        else:
            y = torch.stack([*n, torch.ones_like(n[0])], 2).flatten(1, 2)
            y = (self.a(y) + self.mix(self.along(y))).float().unflatten(1, (-1, 4))
            ma, mb = torch.complex(y[:, :, 0], y[:, :, 1]), torch.complex(y[:, :, 2], y[:, :, 3])
        a, b = a + h * (ma + fz * a + torch.complex(fx, -fy) * b), b + h * (mb + torch.complex(fx, fy) * a - fz * b)
        return self.unit(torch.stack([a.real, a.imag, b.real, b.imag], 2).flatten(1, 2))

ARMS, OUT = ("wave", "wave0"), os.path.join(A.OUT, "wave")

def width(kind, budget=32768):
    return max(C for C in range(4, 257, 4) if sum(p.numel() for p in Wave(kind, C).parameters()) <= budget)

def check():
    torch.manual_seed(0)
    s = torch.randint(0, 2, (16, 5, 8, 8)).float().to(A.DEV)
    for kind in ARMS:
        net = Wave(kind, width(kind)).to(A.DEV); x = net.init(s)
        for _ in range(4): x = net.step(x, s, 1.0)
        length = x.unflatten(1, (-1, 4)).norm(dim=2)
        print(f"{kind:6s} C={net.C} weights {sum(p.numel() for p in net.parameters())} length {float(length.min()):.6f}..{float(length.max()):.6f}")
    # phase equivariance: rotating every incoming spinor by one phase must rotate a message-only step by it
    net = Wave("wave", width("wave")).to(A.DEV)
    with torch.no_grad():
        for p in (*net.u.parameters(), *net.v.parameters()): p.zero_()
        def turn(x):
            y = x.unflatten(1, (-1, 2)); c, d = 0.6, 0.8
            return torch.stack([c * y[:, :, 0] - d * y[:, :, 1], d * y[:, :, 0] + c * y[:, :, 1]], 2).flatten(1, 2)
        x = net.init(s)
        print("wave: largest phase-equivariance error", float((turn(net.step(x, s, 1.0)) - net.step(turn(x), s, 1.0)).abs().max()))

def run():
    os.makedirs(OUT, exist_ok=True)
    for name in ("train.npz", "test.npz"):
        if not os.path.exists(os.path.join(OUT, name)): os.symlink(os.path.join("..", name), os.path.join(OUT, name))
    base = A.OUT; A.Loop, A.width, A.OUT = Wave, width, OUT
    for seed in range(4):
        for kind in ARMS: A.train(kind, seed)
    from adj_match import player
    def record(log, me, you, n, seed, **tags):
        s, h, _ = match(me, you, n, seed=seed)
        with open(os.path.join(OUT, log), "a") as f: f.write(json.dumps(dict(a=me.name, score=round(100 * s, 1), ci=round(100 * h, 1), **tags)) + "\n")
    for seed in range(4):
        wave, wave0 = (player(os.path.join(OUT, f"{k}_{seed}.pt")) for k in ARMS)
        for level in (1, 3, 5):
            for me in (wave, wave0): record("matches.jsonl", me, Edax(level), 200, 4100 + level, edax=level)
        record("h2h.jsonl", wave, wave0, 200, 5200 + seed, b=wave0.name)
        A.Loop = SPIN; spin = player(os.path.join(base, f"spin_{seed}.pt")); A.Loop = Wave
        record("h2h.jsonl", wave, spin, 200, 5200 + seed, b=spin.name)

SPIN = A.Loop
if __name__ == "__main__": check() if sys.argv[1] == "check" else run()

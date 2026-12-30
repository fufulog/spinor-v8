"""One shared 3x3 layer, looped n times, with its weights living in a chosen algebra.

    x_0 = 0,   x_{t+1} = (1 - g) x_t + g * [ K * phi(x_t) + U s ]      s = board planes
    v   = tanh( readout . mean over squares of phi(x_n) )

The state keeps a stationary scale, so running more loops than were trained is well defined.
`algebra` only changes how the free weights expand into the full kernel K:

    real      K is unconstrained                                          9 C^2 weights
    cl20...   channels are multivectors, K acts by the Clifford product    9 C^2 / 2^(p+q)
    d4        channels are functions on the 8 board symmetries and K is a
              group convolution (kernel offsets rotate with the channel)   9 C^2 / 8
"""
import itertools
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

def clifford(p, q):
    """Structure constants G[a,b,c]: e_a e_b = sum_c G[a,b,c] e_c, blades indexed by bitmask."""
    n = p + q; k = 1 << n; G = np.zeros((k, k, k), np.float32)
    for a, b in itertools.product(range(k), repeat=2):
        swaps = sum(bin(a >> (i + 1)).count("1") for i in range(n) if b >> i & 1)
        sign = (-1) ** swaps
        for i in range(p, n):
            if a >> i & b >> i & 1: sign = -sign
        G[a, b, a ^ b] = sign
    return torch.from_numpy(G)

def d4_elements():
    r, m = np.array([[0, -1], [1, 0]]), np.array([[1, 0], [0, -1]])
    return [np.linalg.matrix_power(r, i) @ np.linalg.matrix_power(m, j) for j in range(2) for i in range(4)]

def d4_index():
    """idx[g, h, dx, dy] -> position in the free kernel psi[g^-1 h, g^-1 (dx,dy)] (8 x 9 entries)."""
    els = d4_elements(); find = lambda a: next(i for i, e in enumerate(els) if (e == a).all())
    idx = np.zeros((8, 8, 3, 3), np.int64)
    for g, h, i, j in itertools.product(range(8), range(8), range(3), range(3)):
        inv = np.round(np.linalg.inv(els[g])).astype(int)
        d = inv @ np.array([i - 1, j - 1])
        idx[g, h, i, j] = find(inv @ els[h]) * 9 + (d[0] + 1) * 3 + d[1] + 1
    return torch.from_numpy(idx)

ALGEBRAS = {"real": 1, "cl10": 2, "cl01": 2, "cl20": 4, "cl11": 4, "cl02": 4, "cl30": 8, "cl21": 8, "cl12": 8, "cl03": 8, "d4": 8}
PHI = {"relu": F.relu, "tanh": torch.tanh, "gelu": F.gelu, "silu": F.silu}

class LoopNet(nn.Module):
    def __init__(self, algebra="real", mult=60, gate=0.5, phi="relu", planes=3, learn_gate=False):
        super().__init__()
        k = self.k = ALGEBRAS[algebra]; self.algebra, self.mult, self.C = algebra, mult, k * mult
        self.phi, self.cfg = PHI[phi], dict(algebra=algebra, mult=mult, gate=gate, phi=phi, planes=planes, learn_gate=learn_gate)
        # Fan-in of one real output channel is 9 C weights whatever the algebra.
        std = 1.0 / np.sqrt(9 * self.C)
        self.psi = nn.Parameter(torch.randn(mult, mult, k * 9) * std)
        if algebra == "d4": self.register_buffer("idx", d4_index())
        elif k > 1: self.register_buffer("G", clifford(int(algebra[2]), int(algebra[3])))
        # d4: planes are symmetric scalars, so the embedding is shared by the 8 group channels.
        self.U = nn.Parameter(torch.randn(mult if algebra == "d4" else self.C, planes))
        self.b = nn.Parameter(torch.zeros(mult if algebra == "d4" else self.C))
        self.w = nn.Parameter(torch.zeros(mult if algebra == "d4" else self.C))
        self.v0 = nn.Parameter(torch.zeros(1))
        self.g = nn.Parameter(torch.tensor(float(gate)), requires_grad=learn_gate)
    def params(self): return sum(p.numel() for p in self.parameters() if p.requires_grad)
    def kernel(self):
        m, k = self.mult, self.k
        if k == 1: return self.psi.view(m, m, 3, 3)
        if self.algebra == "d4": W = self.psi[:, :, self.idx]                    # out, in, g, h, 3, 3
        else: W = torch.einsum("oiax,abc->oicbx", self.psi.view(m, m, k, 9), self.G).reshape(m, m, k, k, 3, 3)
        return W.permute(0, 2, 1, 3, 4, 5).reshape(m * k, m * k, 3, 3)
    def spread(self, t): return t.repeat_interleave(8, 0) if self.algebra == "d4" else t
    def forward(self, s, n, every=False, n_free=0):
        K = self.kernel(); g = self.g
        inj = F.conv2d(s, self.spread(self.U)[:, :, None, None], self.spread(self.b))
        x = g * inj; out = []
        w = self.spread(self.w)
        for t in range(1, n + 1):
            x = (1 - g) * x + g * (F.conv2d(self.phi(x), K, padding=1) + inj)
            if every: out.append(torch.tanh(self.phi(x).mean((2, 3)) @ w + self.v0))
        if every: return torch.stack(out)
        return torch.tanh(self.phi(x).mean((2, 3)) @ w + self.v0)

SHIFT = None
def bit_planes(P, O, dev, dtype=torch.float32):
    """(n,3,8,8) planes own / other / empty from uint64 numpy bitboards, unpacked on the device."""
    global SHIFT
    if SHIFT is None or SHIFT.device.type != torch.device(dev).type: SHIFT = torch.arange(64, device=dev)
    p = torch.from_numpy(P.astype(np.int64)).to(dev, non_blocking=True); o = torch.from_numpy(O.astype(np.int64)).to(dev, non_blocking=True)
    a = ((p[:, None] >> SHIFT) & 1).to(dtype); b = ((o[:, None] >> SHIFT) & 1).to(dtype)
    return torch.stack([a, b, 1 - a - b], 1).view(-1, 3, 8, 8)

if __name__ == "__main__":
    import sys
    # Every algebra: associativity of the table, and for d4 exact invariance of the value.
    for name, k in ALGEBRAS.items():
        if name.startswith("cl"):
            G = clifford(int(name[2]), int(name[3]))
            l = torch.einsum("abx,xcd->abcd", G, G); r = torch.einsum("bcx,axd->abcd", G, G)
            print(name, "k", k, "associative", bool((l == r).all()), "squares", [int(G[1 << i, 1 << i, 0]) for i in range(int(np.log2(k)))])
    for name, mult in (("real", 60), ("cl20", 30), ("cl20", 21), ("cl21", 21), ("d4", 15), ("d4", 8)):
        net = LoopNet(name, mult).double(); nn.init.normal_(net.w); s = torch.randn(4, 3, 8, 8).double()
        syms = [torch.rot90(t, i, (2, 3)) for t in (s, s.flip(3)) for i in range(4)]
        v = torch.stack([net(t, 3) for t in syms])
        print(f"{name:5s} mult {mult:3d} channels {net.C:4d} weights {net.params():6d}  spread of v over the 8 symmetries {(v.max(0)[0]-v.min(0)[0]).max().item():.2e}")

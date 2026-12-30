"""Boundary/bulk value network: every learned weight is outside the loop.

    source   j = E * s                          outer: 3x3 encoder of the board planes
    bulk     x_{t+1} = (1-g) x_t + g [ K * phi(x_t) + j ]      K is a FIXED equation, looped n times
    readout  v = tanh( sum over squares, symmetries of w . phi(Q x_n) )       outer

Channels are (species m) x (the 8 board symmetries), so one weight serves all 8 orientations and the
value is exactly invariant under rotating or reflecting the board. `bulk` picks the fixed equation:

    transport  each species moves one square per loop along its own ray             (advection)
    walk       the same, after a Grover reflection mixes the 8 directions           (discrete Dirac / quantum walk)
    diffuse    each species spreads to its neighbours with the 1-2-1 kernel         (heat equation)
    random     a frozen random equivariant stencil per species, unit gain           (control: is the physics needed?)
    none       no propagation at all                                                (control: is the bulk needed?)
    learned    the same per-species stencil, trainable                              (reference, adds 72 m weights)
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from loopnet import d4_elements, d4_index, PHI

E0 = 0  # index of the identity symmetry
def offset(v): return (v[0] + 1) * 3 + v[1] + 1

def fixed_blocks(kind, m, gen=None):
    """Species-diagonal kernels as free equivariant entries psi[species, h, offset]."""
    psi = torch.zeros(m, 8, 9); rays = [(1, 0), (1, 1)]
    for s in range(m):
        d = offset(rays[s % 2])
        if kind == "transport": psi[s, E0, d] = 1.0
        elif kind == "walk": psi[s, :, d] = 2 / 8; psi[s, E0, d] -= 1.0
        elif kind == "diffuse": psi[s, E0] = torch.tensor([1, 2, 1, 2, 4, 2, 1, 2, 1.]) / 16
        elif kind == "none": pass
        elif kind == "random": psi[s] = torch.randn(8, 9, generator=gen) / np.sqrt(72 / 2)
        else: raise ValueError(kind)
    return psi

def ray_index():
    """take[kind, g * 64 + square]: where orientation g reads from, one step along its ray (512 = off board)."""
    els = d4_elements(); t = torch.full((2, 512), 512, dtype=torch.long)
    for kind, v in enumerate(((1, 0), (1, 1))):
        for g, e in enumerate(els):
            dx, dy = e @ np.array(v)
            for x in range(8):
                for y in range(8):
                    if 0 <= x + dx < 8 and 0 <= y + dy < 8: t[kind, g * 64 + 8 * x + y] = g * 64 + 8 * (x + dx) + y + dy
    return t

class BulkNet(nn.Module):
    def __init__(self, bulk="transport", m=18, h=18, gate=0.5, phi="relu", planes=3, kseed=0):
        super().__init__()
        self.cfg = dict(bulk=bulk, m=m, h=h, gate=gate, phi=phi, planes=planes, kseed=kseed)
        self.bulk, self.m, self.h, self.gate, self.phi, self.C = bulk, m, h, gate, PHI[phi], 8 * m
        idx = d4_index(); self.register_buffer("idx", idx)
        self.E = nn.Parameter(torch.randn(m, planes, 9) / 3); self.Eb = nn.Parameter(torch.zeros(m))
        self.Q = nn.Parameter(torch.randn(h, m, 8) / np.sqrt(8 * m)); self.Qb = nn.Parameter(torch.zeros(h))
        self.w = nn.Parameter(torch.zeros(h)); self.v0 = nn.Parameter(torch.zeros(1))
        psi = fixed_blocks("random" if bulk == "learned" else bulk, m, torch.Generator().manual_seed(1000 + kseed))
        if bulk == "learned": self.psi = nn.Parameter(psi)
        elif bulk == "random": self.register_buffer("psi", psi)
        if bulk in ("transport", "walk"): self.register_buffer("take", ray_index())
        # Encoder: a 3x3 stencil per species, rotated for each symmetry. idx[g, e] gives the rotated offsets.
        self.register_buffer("eidx", idx[:, E0] % 9)
        # Readout: Q[h, m, g^-1 k] couples the 8 orientations of a species relative to the output orientation.
        els = d4_elements(); find = lambda a: next(i for i, e in enumerate(els) if (e == a).all())
        rel = torch.tensor([[find(np.round(np.linalg.inv(els[g])).astype(int) @ els[k]) for k in range(8)] for g in range(8)])
        self.register_buffer("rel", rel)
    def outer_params(self): return sum(p.numel() for n, p in self.named_parameters() if n != "psi")
    def bulk_params(self): return self.psi.numel() if self.bulk == "learned" else 0
    def params(self): return self.outer_params() + self.bulk_params()
    def propagate(self, y):
        """One application of the bulk equation to the field y (batch, 8 m, 8, 8)."""
        B = len(y)
        if self.bulk == "none": return torch.zeros_like(y)
        if self.bulk in ("transport", "walk"):
            f = y.reshape(B, self.m, 8, 64)
            if self.bulk == "walk": f = f.mean(2, keepdim=True) * 2 - f
            f = F.pad(f.reshape(B, self.m, 512), (0, 1))
            out = torch.empty(B, self.m, 512, dtype=f.dtype, device=f.device)
            out[:, 0::2] = f[:, 0::2].index_select(2, self.take[0]); out[:, 1::2] = f[:, 1::2].index_select(2, self.take[1])
            return out.view(B, self.C, 8, 8)
        if self.bulk == "diffuse":
            k = torch.tensor([.25, .5, .25], dtype=y.dtype, device=y.device); z = y.reshape(B * self.C, 1, 8, 8)
            return F.conv2d(F.conv2d(z, k.view(1, 1, 3, 1), padding=(1, 0)), k.view(1, 1, 1, 3), padding=(0, 1)).view(B, self.C, 8, 8)
        K = self.psi.view(self.m, 72)[:, self.idx].reshape(self.C, 8, 3, 3)
        return F.conv2d(y, K, padding=1, groups=self.m)
    def read(self, x, Q):
        y = self.phi(F.conv2d(self.phi(x), Q[:, :, None, None], self.Qb.repeat_interleave(8)))
        return torch.tanh(y.mean((2, 3)).view(len(y), self.h, 8).mean(2) @ self.w + self.v0)
    def forward(self, s, n, every=False):
        g = self.gate
        enc = self.E[:, :, self.eidx].permute(0, 2, 1, 3, 4).reshape(self.C, -1, 3, 3)
        j = F.conv2d(s, enc, self.Eb.repeat_interleave(8), padding=1)
        Q = self.Q[:, :, self.rel].permute(0, 2, 1, 3).reshape(8 * self.h, self.C)
        x = j; out = []
        for _ in range(n):
            x = (1 - g) * x + g * (self.propagate(self.phi(x)) + j)
            if every: out.append(self.read(x, Q))
        return torch.stack(out) if every else self.read(x, Q)

if __name__ == "__main__":
    for bulk in ("transport", "walk", "diffuse", "random", "none", "learned"):
        net = BulkNet(bulk).double(); nn.init.normal_(net.w, std=3.0); s = torch.randn(4, 3, 8, 8).double()
        v = torch.stack([net(t, 3) for t in [torch.rot90(q, i, (2, 3)) for q in (s, s.flip(3)) for i in range(4)]])
        imp = torch.zeros(1, 3, 8, 8).double(); imp[0, 0, 3, 3] = 1
        print(f"{bulk:9s} outer {net.outer_params():5d}  bulk {net.bulk_params():6d}  values {v[0].detach().numpy().round(3)}  symmetry error {(v.max(0)[0]-v.min(0)[0]).max().item():.1e}")

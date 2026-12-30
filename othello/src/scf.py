"""Self-consistent version of the kinetic action (prototype, autograd).

Each side's policy at ply t is pi_t(x) ~ L_t(x) exp(q_t(x)). The action with that policy is
    F = sum_t (-1)^t H_t + (-1)^T log-odds,      H_t = log N_t - <q_t>,   N_t = sum_x L_t(x) exp(q_t(x)).
At the saddle point q_t(x) equals the mover's marginal future value of playing x, which is what one
backward pass returns. q = 0 is the uniform flow; iterating gives the self-consistent field."""
import numpy as np, torch
import torch.nn.functional as F
from arena import *
DEV = "cuda"
def _rays():
    r = torch.full((64, 8, 7), 64, dtype=torch.long)
    for s in range(64):
        for d, (dx, dy) in enumerate(((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))):
            x, y = s >> 3, s & 7
            for k in range(7):
                x += dx; y += dy
                if not (0 <= x < 8 and 0 <= y < 8): break
                r[s, d, k] = 8 * x + y
    return r
RAYS = _rays().to(DEV)

def step(a, b, q):
    """One ply for the side holding `a`. Returns the new fields (already swapped), entropy and pass probability."""
    B = len(a); pad = torch.zeros(B, 1, device=a.device); ra = torch.cat([a, pad], 1)[:, RAYS]; rb = torch.cat([b, pad], 1)[:, RAYS]
    e = (1 - a - b).clamp(min=0); run = torch.cumprod(rb, -1); f = run[..., :6] * ra[..., 1:]            # f[k]: exactly k+1 flips
    any_d = f.sum(-1).clamp(max=1); legal = e * (1 - torch.prod(1 - any_d, -1))
    npass = torch.prod(1 - legal.clamp(max=1), -1); w = torch.exp(q)
    N = (legal * w).sum(-1); rate = (1 - npass) / (N + 1e-9)
    pi = rate[:, None] * legal * w; H = torch.log(N + npass + 1e-9) - (pi * q).sum(-1)
    tail = torch.flip(torch.cumsum(torch.flip(f, [-1]), -1), [-1]); flow = (rate[:, None] * w * e)[..., None, None] * tail
    flips = torch.zeros(B, 65, device=a.device).scatter_add(1, RAYS[..., :6].reshape(1, -1).expand(B, -1), flow.reshape(B, -1))[:, :64]
    na, nb = a + pi + flips, (b - flips).clamp(min=0); s = (na + nb).clamp(min=1)
    return nb / s, na / s, H, legal

def action(P, O, iters=0, damp=1.0, plies=None, end=True, batch=512, clamp=4.0):
    """Free energy for the side to move after `iters` self-consistency sweeps (list of values, one per sweep)."""
    out = [[] for _ in range(iters + 1)]; empt = 64 - popcount(P | O); order = np.argsort(empt)
    for i in range(0, len(P), batch):
        j = order[i:i + batch]; T = int(empt[j].max()) + 4
        if plies: T = min(T, plies)
        bits = lambda x: torch.from_numpy(np.unpackbits(x[j].copy().view(np.uint8).reshape(-1, 8), axis=1, bitorder="little").astype(np.float32)).to(DEV)
        a0, b0 = bits(P), bits(O); q = torch.zeros(T, len(j), 64, device=DEV)
        for it in range(iters + 1):
            grad = it < iters; q_ = q.clone().requires_grad_(grad)
            with torch.set_grad_enabled(grad):
                a, b, F_, sg, legs = a0, b0, 0.0, 1.0, []
                for t in range(T):
                    a, b, H, leg = step(a, b, q_[t]); F_ = F_ + sg * H; sg = -sg; legs.append(leg.detach())
                if end:
                    m = a - b; mu = m.sum(1); var = (a + b - m * m).sum(1) + 1e-6; z = mu / torch.sqrt(2 * var)
                    F_ = F_ + sg * (torch.log(torch.special.erfc(-z) + 1e-7) - torch.log(torch.special.erfc(z) + 1e-7))
            out[it].append(F_.detach().cpu().numpy())
            if grad:
                g, = torch.autograd.grad(F_.sum(), q_)
                with torch.no_grad():
                    s = torch.tensor([1.0 if t % 2 == 0 else -1.0 for t in range(T)], device=DEV)[:, None, None]
                    L = torch.stack(legs); w = torch.exp(q); pi = L * w / ((L * w).sum(-1, keepdim=True) + 1e-9)
                    U = q + s * g / (pi + 1e-4)                      # dF/dq = pi (U - q - mean), for the mover
                    U = U - (pi * U).sum(-1, keepdim=True)
                    q = ((1 - damp) * q + damp * U).clamp(-clamp, clamp)
    inv = np.empty(len(P), int); inv[order] = np.arange(len(P)); return [np.concatenate(o)[inv] for o in out]

if __name__ == "__main__":
    import time; from referee import *; from analytic import free_energy
    R = Referee(); sel = np.arange(len(R.cP)); t = time.time(); v = action(R.cP, R.cO, iters=0)[0]
    c = free_energy(R.cP, R.cO); print("torch vs C++ uniform flow: corr %.5f, %.1fs" % (np.corrcoef(v, c)[0, 1], time.time() - t)); R.line("uniform flow (torch)", R.values(-v))
    for damp in (0.5, 1.0):
        t = time.time(); vs = action(R.cP, R.cO, iters=4, damp=damp)
        for k, v in enumerate(vs): R.line(f"self-consistent, damping {damp}, sweep {k}", R.values(-v))
        print("%.0fs" % (time.time() - t), flush=True)

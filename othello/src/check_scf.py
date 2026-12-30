"""Finite-difference check of the hand-written adjoint."""
import numpy as np, ctypes
from arena import *; from scf_py import *
rng = np.random.default_rng(0)
for plies in (1, 2, 7, 24):
    worst = 0; worstg = 0
    for trial in range(6):
        P, O = random_positions(1, 24, 100 + trial); base = np.concatenate([np.clip(planes(P, O)[0], 0, 1), np.clip(-planes(P, O)[0], 0, 1)]).astype(float)
        ab = 0.75 * base + rng.random(128) * 0.1; q = rng.normal(size=(plies, 64)) * 0.7; grad = np.empty(128); gains = np.empty((plies, 64))
        sl.scf_density_grad(f64p(ab), f64p(q), plies, f64p(grad), f64p(gains)); num = np.empty(128)
        for i in range(128):
            h = 1e-6; u = ab.copy(); u[i] += h; d = ab.copy(); d[i] -= h
            num[i] = (sl.scf_density(f64p(u), f64p(q), plies) - sl.scf_density(f64p(d), f64p(q), plies)) / (2 * h)
        worst = max(worst, np.abs(num - grad).max() / np.abs(num).max())
    print(f"{plies:3d} plies: largest relative error of dF/d(density) {worst:.1e}")

"""Independent float64 replay of the side registers. No corpus bytes printed."""
import csv
from pathlib import Path

import numpy as np

V8, OUT = Path("runs/v8"), Path("runs/v9/audit")
H, D = 8, 4
N = 256 * H * (4 * 3 + 1) + H * D + 256 * H * D
I = np.eye(4)


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    assert n.min() > 1e-9
    return x / n


def mul(x, y):
    p, q = x[..., 1:], y[..., 1:]
    a, b = x[..., :1], y[..., :1]
    return np.concatenate((a * b - (p * q).sum(-1, keepdims=True),
                           a * q + b * p + np.cross(p, q)), axis=-1)


def read(seed):
    raw = np.fromfile(V8 / f"train/r8bus_spin4_kr_{seed}.f32", "<f4")[-N:].astype(float)
    def take(*shape):
        nonlocal raw
        n = np.prod(shape)
        a, raw = raw[:n], raw[n:]
        return a.reshape(*shape)
    l, r, u = (unit(take(256, H, 4)) for _ in range(3))
    a, s, w = np.exp(take(256, H)), unit(take(H, 4)), take(256, H * 4)
    assert raw.size == 0
    r[..., 1:] *= -1
    R = np.stack([mul(mul(l, e), r) for e in I], axis=-1)
    assert np.max(np.abs(R @ R.swapaxes(-2, -1) - I)) < 1e-13
    assert np.min(np.linalg.det(R)) > 1-1e-13
    return R, a, u, s, w


def mv(a, b):
    return (a @ b[..., None])[..., 0]


def tangent(s):
    return I - s[..., :, None] * s[..., None, :]


def summarize(path, rows):
    with (OUT / path).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def audit(seed, x, lags, local):
    R, a, u, s0, W = read(seed)
    rng = np.random.default_rng(seed)
    s = np.broadcast_to(s0, (x.shape[0], H, D)).copy()
    approx = -s
    jj = tangent(s)
    z0 = unit(mv(jj, rng.normal(size=s.shape)))
    small, eps = unit(s + 1e-6*z0), 1e-6
    log_keep = np.zeros(s.shape[:-1])
    hist = []
    for t, b in enumerate(x.T, 1):
        r, alpha, anchor = R[b], a[b], u[b]
        def step(state):
            return unit(mv(r, state) + alpha[..., None] * anchor)
        v = mv(r, s)
        c = (v * anchor).sum(-1)
        d2 = 1 + alpha * alpha + 2 * alpha * c
        y = step(s)
        J = (tangent(y) @ r) / np.sqrt(d2[..., None, None])
        if t <= 3:
            sv = np.linalg.svd(J[:100] @ tangent(s[:100]), compute_uv=False)
            theory = np.stack([1/np.sqrt(d2), 1/np.sqrt(d2), abs(1 + alpha*c)/d2], -1)
            np.testing.assert_allclose(sv[..., :3], theory[:100], rtol=1e-10, atol=1e-12)
        dot = (y * anchor).sum(-1)
        if a.max() < 1:
            length = alpha*dot + np.sqrt(1 - alpha*alpha*(1-dot*dot))
            rec = mv(r.swapaxes(-1,-2), length[...,None] * y - alpha[...,None] * anchor)
            assert abs(rec-s).max() < 1e-12
        hist.append(np.stack([alpha/(1+alpha), c, 1/np.sqrt(d2), abs(1+alpha*c)/d2], -1))
        jj = J @ jj
        log_keep -= np.log1p(alpha)
        approx = step(approx)
        small = step(small)
        s = y
        if t in (1, 2, 4, 8, 16, 32, 64, 96, 128):
            smax = np.linalg.svd(jj, compute_uv=False)[..., 0]
            err = np.linalg.norm(mv(jj, z0)-(small-s)/eps, axis=-1)
            assert np.median(err / (1 + smax)) < 5e-5
            flip = np.linalg.norm(s-approx, axis=-1)
            row = dict(seed=seed, t=t, n=smax.size, naive_med=np.median(np.exp(log_keep)),
                       op_med=np.median(smax), op_p95=np.quantile(smax, .95),
                       op_gt1=(smax>1).mean(), antipode_med=np.median(flip/2),
                       antipode_p95=np.quantile(flip/2, .95),
                       logit_rms=np.sqrt(np.mean(((s-approx).reshape(-1, 32)@W.T)**2)),
                       fd_med=np.median(err / (1+smax)))
            lags.append(row)
            if t in (16, 128):
                print("product", {k: round(float(v), 8) for k,v in row.items()})
    data = np.array(hist)
    groups = {"all":np.ones(256, bool)}
    for group, codes in (("space",b" "),("newline",b"\n"),("syntax",b"[](){};:,.="),
                         ("id",b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")):
        groups[group] = np.isin(np.arange(256), list(codes))
    print("seed",seed, "all 2048 gates", (a/(1+a)).min(), (a/(1+a)).max(), "max alpha", a.max())
    for group, mask in groups.items():
        g, c, q, z = data[mask[x.T]].reshape(-1,4).T
        row = dict(seed=seed, group=group, n=g.size, gate=g.mean(), alignment=c.mean(),
                   op_mean=q.mean(), op_geom=np.exp(np.log(q).mean()), op_gt1=(q>1).mean(),
                   log_volume=np.log(q*q*z).mean(), op_max=q.max(), gate_max=g.max())
        print(group, {k:round(float(v),5) for k,v in row.items() if k not in ("group","n","seed")})
        local.append(row)


if __name__ == "__main__":
    X = np.fromfile(V8 / "data/train.bin", "u1").reshape(18_000, 129)[16_000:, :128]
    lags, local = [], []
    for seed in (42, 137):
        audit(seed, X, lags, local)
    summarize("lags.csv", lags)
    summarize("gates.csv", local)

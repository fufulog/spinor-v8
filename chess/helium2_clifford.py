"""Driver for helium2_clifford.cpp:
1. Finite-difference gradient check across all signatures & modes
2. Train C=8 (~2.6K params) across sig=0..5 (Cl(2,1), Cl(1,2), Cl(3,0), Cl(0,3), Real, Local)
   and mode=0 (contractive radial squash) & mode=1 (global energy-conserving wave)
3. Sweep n=1..12 on held-out worker test set (53K positions) & 4K moves
4. Test D1 (C=16 vs C=8 vs C=4) and D2 (SVD of M, N)
"""
import ctypes as ct
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
from astra4_prep import getdata, D, E

ROOT, CHILD, SPLIT = getdata()
LIB = ct.CDLL(str(D / "helium2_clifford.so"))
vp = ct.c_void_p
ci = ct.c_int
LIB.clifford_param_count.argtypes = [ci]
LIB.clifford_param_count.restype = ci
LIB.clifford_batch.argtypes = [vp, vp, ci, ci, ci, ci, ci, ci, vp, vp, vp, vp]
LIB.clifford_batch.restype = ct.c_double

SIG_NAMES = {0: "Cl(2,1)", 1: "Cl(1,2)", 2: "Cl(3,0)", 3: "Cl(0,3)", 4: "Real", 5: "Local"}
MODE_NAMES = {0: "squash_fp", 1: "wave_norm", 2: "damped_fp"}


def ptr(a):
    return None if a is None else a.ctypes.data


def call_batch(w, ix, C, sig, mode, loops, train_all=1, data=ROOT, grad=False, norms=False):
    ix = np.ascontiguousarray(ix, dtype=np.int32)
    dw = np.empty_like(w) if grad else None
    pr = None if grad else np.empty((len(ix), loops), np.float32)
    nr = np.empty((len(ix), loops + 1), np.float32) if norms else None
    loss = LIB.clifford_batch(
        ptr(data), ptr(ix), len(ix), C, sig, mode, loops, train_all,
        ptr(w), ptr(dw), ptr(pr), ptr(nr)
    )
    if grad:
        return loss, dw
    if norms:
        return loss, pr, nr
    return loss, pr


def offsets(C):
    W = 8 * C
    o = 0
    d = {}
    for k, sz in [("base", 13), ("bias", 1), ("rights", 4), ("ep", 8), ("check", 1),
                  ("E_tok", 13 * W), ("E_pos", 12 * W), ("M", C * C), ("N", C * C),
                  ("dt", 1), ("beta", 1), ("W_out", 13 * W)]:
        d[k] = (o, o + sz)
        o += sz
    assert o == LIB.clifford_param_count(C)
    return d


def init_weights(C, seed=11):
    rng = np.random.default_rng(seed)
    n = LIB.clifford_param_count(C)
    W = 8 * C
    O = offsets(C)
    w = np.zeros(n, np.float32)
    # Material skip init = 0? Let's init tiny material skip to speed convergence (learned freely!)
    w[O["base"][0] + 1:O["base"][0] + 7] = np.array([1, 3, 3, 5, 9, 0], np.float32) * 0.25
    w[O["base"][0] + 7:O["base"][0] + 13] = -w[O["base"][0] + 1:O["base"][0] + 7]
    w[O["E_tok"][0]:O["E_tok"][1]] = rng.standard_normal(13 * W) * 0.15
    w[O["E_pos"][0]:O["E_pos"][1]] = rng.standard_normal(12 * W) * 0.05
    w[O["M"][0]:O["M"][1]] = rng.standard_normal(C * C) * (0.5 / math.sqrt(C))
    w[O["N"][0]:O["N"][1]] = rng.standard_normal(C * C) * (0.15 / math.sqrt(C))
    w[O["dt"][0]] = 0.0  # sigmoid -> 0.225
    w[O["beta"][0]] = 0.0  # sigmoid -> 0.5
    w[O["W_out"][0]:O["W_out"][1]] = rng.standard_normal(13 * W) * (0.05 / math.sqrt(W))
    return w


def bce_np(z, y):
    z = z.astype(np.float64)
    return np.logaddexp(0.0, z) - z * y


def grad_check():
    print("=== Gradient check ===")
    ix = SPLIT["train"][:32]
    C = 4
    rng = np.random.default_rng(123)
    for sig in range(6):
        for mode in (0, 1, 2):
            w = init_weights(C, seed=7 + sig * 3 + mode)
            loss, g = call_batch(w, ix, C, sig, mode, 3, train_all=1, grad=True)
            # Check random directions across whole vector
            max_rel = 0.0
            max_abs = 0.0
            for _ in range(5):
                v = rng.standard_normal(len(w)).astype(np.float32)
                v /= np.linalg.norm(v)
                eps = 1e-2
                lp, _ = call_batch(w + eps * v, ix, C, sig, mode, 3, train_all=1)
                lm, _ = call_batch(w - eps * v, ix, C, sig, mode, 3, train_all=1)
                fd = (lp - lm) / (2.0 * eps)
                an = float(np.dot(g, v))
                ae = abs(fd - an)
                re = ae / max(abs(fd), abs(an), 1e-4)
                max_abs = max(max_abs, ae)
                max_rel = max(max_rel, re)
            print(f"  sig={SIG_NAMES[sig]:7s} mode={MODE_NAMES[mode]:9s} loss={loss:.5f} max_abs={max_abs:.2e} max_rel={max_rel:.2e}", flush=True)
            assert max_rel < 2e-2 or max_abs < 2e-4, f"Grad check failed for {sig} {mode}"
    print("ALL GRAD CHECKS PASSED!\n", flush=True)


def move_hit(child_preds, beg, size, valid_m):
    # child_preds: (len(CHILD), loops)
    loops = child_preds.shape[1]
    hits = np.zeros(loops)
    n_mv = len(beg)
    for l in range(loops):
        sc = -child_preds[:, l]
        # pick best valid child per root
        ok = 0.0
        for i in range(n_mv):
            s = beg[i]
            e = s + size[i]
            # mask illegal? M[:,3]==0 already excluded from CHILD? Let's check using SPLIT
            pass
    return hits


def eval_model(w, C, sig, mode, loops_eval=(1, 2, 3, 4, 5, 6, 8, 12)):
    test_ix = SPLIT["test"]
    y_test = 1.0 / (1.0 + np.exp(-ROOT["cp"][test_ix].astype(np.float64) / 400.0))
    cp_test = ROOT["cp"][test_ix]
    ok_sign = np.abs(cp_test) > 50
    maxL = max(loops_eval)
    preds = []
    norms = []
    for i in range(0, len(test_ix), 4096):
        _, pr, nr = call_batch(w, test_ix[i:i + 4096], C, sig, mode, maxL, train_all=1, norms=True)
        preds.append(pr)
        norms.append(nr)
    preds = np.concatenate(preds, axis=0)
    norms = np.concatenate(norms, axis=0)
    # Also compute held-out move accuracy on CHILD (moves 2000..5999)
    global _MV_DATA
    if _MV_DATA is None:
        m = np.loadtxt(D / "moves.tsv", usecols=(0, 2, 3, 4), dtype=int)
        beg = np.flatnonzero(np.r_[True, np.diff(m[:, 0]) != 0])
        size = np.diff(np.r_[beg, len(m)])
        quiet = np.add.reduceat(m[:, 1] * m[:, 2], beg) > 0
        _MV_DATA = (m, beg, size, quiet)
    m, beg, size, quiet = _MV_DATA
    c_ix = np.arange(len(CHILD), dtype=np.int32)
    cpreds = []
    for i in range(0, len(c_ix), 4096):
        _, pr = call_batch(w, c_ix[i:i + 4096], C, sig, mode, maxL, train_all=1, data=CHILD)
        cpreds.append(pr)
    cpreds = np.concatenate(cpreds, axis=0)
    out = {}
    for l in loops_eval:
        z = preds[:, l - 1]
        bc = float(bce_np(z, y_test).mean())
        sg = float(((z[ok_sign] > 0) == (cp_test[ok_sign] > 0)).mean())
        nm = float(norms[:, l].mean() / max(norms[:, 3].mean(), 1e-8))
        # move hit on moves 2000..5999
        pc = np.round(cpreds[:, l - 1].astype(np.float64), 6)
        pc[m[:, 3] == -1] = -1e8
        pc[m[:, 3] == 0] = 0.0
        best = np.minimum.reduceat(pc, beg)
        tied = (pc == np.repeat(best, size))
        hit = np.add.reduceat(tied * m[:, 1], beg) / np.add.reduceat(tied, beg)
        mv = float(hit[2000:].mean())
        qmv = float(hit[2000:][quiet[2000:]].mean())
        out[str(l)] = dict(bce=bc, sign=sg, move=mv, qmove=qmv, norm_rel=nm)
    return out


_MV_DATA = None


def run_job(job):
    C, sig, mode, seed, epochs = job
    tag = f"c{C}_{SIG_NAMES[sig]}_{MODE_NAMES[mode]}_s{seed}_e{epochs}".replace("(", "").replace(")", "").replace(",", "")
    out_path = H / "astra4_evidence" / "helium2_cl_v2" / f"{tag}.json"
    if out_path.exists():
        return json.loads(out_path.read_text())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = init_weights(C, seed=seed)
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    train_ix = SPLIT["train"]
    rng = np.random.default_rng(seed + 1000)
    bs = 512
    steps_per_ep = len(train_ix) // bs
    total_steps = epochs * steps_per_ep
    t0 = time.perf_counter()
    step = 0
    for ep in range(epochs):
        perm = rng.permutation(train_ix)[:steps_per_ep * bs].reshape(-1, bs)
        for batch in perm:
            n_l = int(rng.choice([1, 2, 3]))
            _, g = call_batch(w, batch, C, sig, mode, n_l, train_all=1, grad=True)
            step += 1
            f = step / total_steps
            lr = 0.015 * (0.05 + 0.95 * math.cos(0.5 * math.pi * f) ** 2)
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w -= lr * (m / (1.0 - 0.9 ** step)) / (np.sqrt(v / (1.0 - 0.999 ** step)) + 1e-8)
    dt_train = time.perf_counter() - t0
    np.save(out_path.with_suffix(".npy"), w)
    res = eval_model(w, C, sig, mode)
    O = offsets(C)
    Mmat = w[O["M"][0]:O["M"][1]].reshape(C, C)
    sv = np.linalg.svd(Mmat, compute_uv=False)
    U, S, Vt = np.linalg.svd(Mmat, full_matrices=False)
    w_svd = w.copy()
    k = max(1, C // 2)
    M_low = (U[:, :k] * S[:k]) @ Vt[:k, :]
    w_svd[O["M"][0]:O["M"][1]] = M_low.ravel()
    res_svd = eval_model(w_svd, C, sig, mode, loops_eval=(3, 4))
    out = dict(
        tag=tag, C=C, params=len(w), sig=SIG_NAMES[sig], mode=MODE_NAMES[mode],
        seed=seed, epochs=epochs, train_sec=round(dt_train, 2),
        dt=float(0.45 / (1.0 + math.exp(-float(w[O["dt"][0]])))),
        beta=float(1.0 / (1.0 + math.exp(-float(w[O["beta"][0]])))),
        M_sv=[round(float(x), 4) for x in sv],
        eval=res,
        svd_half_eval=res_svd,
    )
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(
        f"{tag:28s} p={len(w):4d} t={dt_train:5.1f}s | "
        f"n1={res['1']['bce']:.5f} n2={res['2']['bce']:.5f} n3={res['3']['bce']:.5f}/{res['3']['move']:.3f} "
        f"n4={res['4']['bce']:.5f}/{res['4']['move']:.3f} n8={res['8']['bce']:.5f}/{res['8']['move']:.3f} "
        f"n12={res['12']['bce']:.5f} | d43={res['4']['bce']-res['3']['bce']:+.5f} svd3={res_svd['3']['bce']:.5f}",
        flush=True,
    )
    return out


if __name__ == "__main__":
    if "--check" in sys.argv:
        grad_check()
        sys.exit(0)
    # 1. Quick grad check
    grad_check()
    # 2. Core K1/K2/B2 matrix at C=8 (~2.6K params), 2 seeds, 2 epochs each (~800K pos views)
    jobs = []
    # Main sweep: all 6 sigs x 2 modes (squash_fp, wave_norm) at C=8, 2 seeds, 1 epoch first for fast turnaround
    ep = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    n_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    for mode in (0, 1):
        for sig in range(6):
            for seed in (11, 23):
                jobs.append((8, sig, mode, seed, ep))
    # D1 scaling check: C=4 and C=16 on Cl(2,1) and Cl(3,0) in squash_fp
    for C in (4, 16):
        for sig in (0, 2):
            for seed in (11, 23):
                jobs.append((C, sig, 0, seed, ep))
    with ProcessPoolExecutor(n_workers) as pool:
        results = list(pool.map(run_job, jobs))
    summary = H / "astra4_evidence" / "helium2_cl_v2" / "summary.json"
    summary.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved {len(results)} runs to {summary}")

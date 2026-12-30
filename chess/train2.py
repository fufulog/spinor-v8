"""Round 3 trainer. args: arm C epochs tag [nmax=3] [threads=2]. Same data/split/schedule as round 2 (train.py)."""
import sys, json, time, random, numpy as np, torch, chess
from loopnet2 import LoopNet2, encode2
arm, C, epochs, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
nmax = int(sys.argv[5]) if len(sys.argv) > 5 else 3
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 2); torch.manual_seed(0); random.seed(0)
X = torch.tensor(np.load("X2.npy"), dtype=torch.float32); X[..., 12:] /= 2
cp = torch.tensor(np.load("data.npz")["y"], dtype=torch.float32)
P = torch.sigmoid(cp / 400.0); NT = 2000
Xte, Pte, cpte = X[:NT], P[:NT], cp[:NT]; Xtr, Ptr = X[NT:], P[NT:]
m = LoopNet2(arm, C); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
bs = 1024; steps = int(__import__("os").environ.get("MAXSTEPS", epochs * (len(Xtr) // bs))); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
bce = torch.nn.functional.binary_cross_entropy_with_logits
t0 = time.time(); curve = []
for s in range(steps):
    idx = torch.randint(0, len(Xtr), (bs,)); n = random.randint(1, nmax)
    outs = m(Xtr[idx], n, all_loops=True); loss = sum(bce(o, Ptr[idx]) for o in outs) / len(outs)
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if s % 100 == 0: curve.append((s, round(loss.item(), 5))); print(s, steps, curve[-1][1], f"{time.time()-t0:.0f}s", flush=True)
def test(n):
    with torch.no_grad():
        lg = m(Xte, n); l = bce(lg, Pte).item()
        mask = cpte.abs() > 50; acc = ((lg[mask] > 0) == (cpte[mask] > 0)).float().mean().item()
    return l, acc
fens = [l.strip().split(";") for l in open("fens.txt")][:1000]
cache = []
for fen, _, best in fens:
    b = chess.Board(fen); ms = list(b.legal_moves); xs = []; forced = None
    for mv in ms:
        b.push(mv)
        if b.is_checkmate(): forced = mv
        e = encode2(b); e[..., 12:] /= 2; xs.append(e); b.pop()
    cache.append((ms, torch.tensor(np.stack(xs)), forced, best))
def move_match(n):
    hit = 0
    with torch.no_grad():
        for ms, xs, forced, best in cache:
            choice = forced if forced is not None else ms[int(torch.argmin(m(xs, n)))]
            hit += choice.uci() == best
    return hit / len(cache)
res = {"arm": arm, "C": C, "k": m.k, "params": m.nparams(), "train_loops_max": nmax, "secs": round(time.time() - t0),
       "dt": float(m.step_dt()), "curve": curve, "by_loops": {}}
for n in [1, 2, 3, 4, 5, 6, 8, 12, 16]:
    l, a = test(n); res["by_loops"][n] = {"test_bce": round(l, 5), "sign_acc": round(a, 4), "move_match": round(move_match(n), 4)}
json.dump(res, open(f"res3_{tag}.json", "w"), indent=1); torch.save(m.state_dict(), f"model3_{tag}.pt")
print(tag, res["params"], {k: (v["test_bce"], v["move_match"]) for k, v in res["by_loops"].items()})

import sys, json, time, random, numpy as np, torch, chess
from loopnet import LoopNet, encode
alg, C, epochs, tag = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
nmax = int(sys.argv[5]) if len(sys.argv) > 5 else 3
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 2); torch.manual_seed(0); random.seed(0)
d = np.load("data.npz"); X = torch.tensor(d["X"], dtype=torch.float32); cp = torch.tensor(d["y"], dtype=torch.float32)
P = torch.sigmoid(cp / 400.0); NT = 2000
Xte, Pte, cpte = X[:NT], P[:NT], cp[:NT]; Xtr, Ptr = X[NT:], P[NT:]
m = LoopNet(alg, C); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
bs = 1024; steps = epochs * (len(Xtr) // bs); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
bce = torch.nn.functional.binary_cross_entropy_with_logits
t0 = time.time(); curve = []
for s in range(steps):
    idx = torch.randint(0, len(Xtr), (bs,)); n = random.randint(1, nmax)     # random loop count per batch
    outs = m(Xtr[idx], n, all_loops=True); loss = sum(bce(o, Ptr[idx]) for o in outs) / len(outs); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if s % 200 == 0: curve.append((s, round(loss.item(), 5)))
def test(n):
    with torch.no_grad():
        lg = m(Xte, n); l = bce(lg, Pte).item()
        mask = cpte.abs() > 50; acc = ((lg[mask] > 0) == (cpte[mask] > 0)).float().mean().item()
    return l, acc
# move match vs Stockfish best move, 1-ply: pick move that minimises opponent's value
fens = [l.strip().split(";") for l in open("fens.txt")][:1000]
def move_match(n):
    hit = 0
    for fen, _, best in fens:
        b = chess.Board(fen); ms = list(b.legal_moves); xs = []; forced = None
        for mv in ms:
            b.push(mv)
            if b.is_checkmate(): forced = mv
            xs.append(encode(b)); b.pop()
        if forced is None:
            with torch.no_grad(): v = m(torch.tensor(np.stack(xs)), n)
            choice = ms[int(torch.argmin(v))]
        else: choice = forced
        hit += choice.uci() == best
    return hit / len(fens)
res = {"alg": alg, "C": C, "D": m.D, "params": m.nparams(), "train_loops_max": nmax, "secs": round(time.time() - t0),
       "curve": curve, "by_loops": {}}
for n in [1, 2, 3, 4, 5, 6, 8]:
    l, a = test(n); res["by_loops"][n] = {"test_bce": round(l, 5), "sign_acc": round(a, 4), "move_match": round(move_match(n), 4)}
json.dump(res, open(f"res_{tag}.json", "w"), indent=1); torch.save(m.state_dict(), f"model_{tag}.pt")
print(tag, res["params"], {k: (v["test_bce"], v["move_match"]) for k, v in res["by_loops"].items()})

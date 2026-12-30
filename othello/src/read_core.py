"""What does the learned boundary core use? Zero out one input at a time and see how much of its own judgement is lost."""
import sys; from referee import *; import core; from core import *
net = core.load(os.path.join(ROOT, "runs/core", sys.argv[1] + ".pt")); print("mix (F uniform, F guided, log-odds, const): opening-end slope", (net.mix[0] + net.mix.new_tensor([0, 1., 0, 0])).tolist(), net.mix[1].tolist())
R = Referee(); sq, sc = features(R.cP, R.cO, net.use == "field"); sq, sc = torch.from_numpy(sq).to(DEV), torch.from_numpy(sc).to(DEV)
def val(a, b):
    with torch.inference_mode(): return torch.cat([net(a[i:i+16384], b[i:i+16384]) for i in range(0, len(a), 16384)]).cpu().numpy().astype(float)
base = val(sq, sc); R.line("core as trained", R.values(-base)); names = ["own discs", "other discs", "legal now", "value of moves (backward)", "dF/d own (backward)", "dF/d other (backward)", "expected final owner", "other side's next moves"]
for c, n in enumerate(names): a = sq.clone(); a[..., c] = sq[..., c].mean(0, keepdim=True); R.line("  without " + n, R.values(-val(a, sc)))
for c, n in ((0, "F uniform"), (1, "F guided"), (2, "log-odds of the end")): b = sc.clone(); b[:, c] = 0; R.line("  without scalar " + n, R.values(-val(sq, b)))
R.line("  only the scalars (F, F guided, odds)", R.values(-val(sq * 0, sc)))

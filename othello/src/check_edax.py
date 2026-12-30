"""Check the batch wrapper against Edax's own test suite of exactly solved endgames."""
import glob, subprocess, sys, tempfile, os, time, numpy as np
from arena import ROOT
exe, ev = os.path.join(ROOT, "opponents/edax/edax_batch"), os.path.join(ROOT, "opponents/edax/data/eval.dat")
def score(P, O, level, workers=14):
    with tempfile.TemporaryDirectory() as d:
        np.stack([P, O], 1).astype(np.uint64).tofile(d + "/in"); subprocess.run([exe, str(level), str(workers), d + "/in", d + "/out", ev], check=True, stdout=subprocess.DEVNULL)
        r = np.fromfile(d + "/out", np.int8).reshape(-1, 2); return r[:, 0].astype(int), r[:, 1].astype(int)
if __name__ == "__main__":
    P, O, best = [], [], []
    for f in sorted(glob.glob(sys.argv[1] + "/fforum-1-19.obf")) + sorted(glob.glob(sys.argv[1] + "/fforum-20-39.obf")):
        for line in open(f):
            if ";" not in line: continue
            b, side = line[:64], line[65]; me = side; op = "O" if side == "X" else "X"
            P.append(sum(1 << i for i, c in enumerate(b) if c == me)); O.append(sum(1 << i for i, c in enumerate(b) if c == op))
            best.append(max(int(t.split(":")[1]) for t in line[66:].split(";") if ":" in t))
    P, O, best = np.array(P, np.uint64), np.array(O, np.uint64), np.array(best); e = 64 - np.bitwise_count(P | O).astype(int)
    k = e <= 21; t = time.time(); s, m = score(P[k], O[k], 21); print("exact endgames", k.sum(), "scores equal to the published solution:", int((s == best[k]).sum()), "time %.1fs" % (time.time() - t))

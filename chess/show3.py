import json, glob
rows = sorted(glob.glob("res3_*.json"))
ns = ["1","2","3","4","5","6","8","12","16"]
print(f"{'arm':22s} {'params':>6s} {'dt':>5s} | test BCE by loops " + " ".join(f"{n:>6s}" for n in ns))
for f in rows:
    r = json.load(open(f)); b = r["by_loops"]
    print(f"{r['arm']:22s} {r['params']:6d} {r['dt']:5.2f} | bce  " + " ".join(f"{b[n]['test_bce']:6.4f}" for n in ns))
    print(f"{'':36s}| sign " + " ".join(f"{b[n]['sign_acc']:6.3f}" for n in ns))
    print(f"{'':36s}| move " + " ".join(f"{b[n]['move_match']:6.3f}" for n in ns))
print("refs: material BCE 0.4615, move 0.214 (1000 pos); round-2 best BCE 0.4563 at n=2-3")

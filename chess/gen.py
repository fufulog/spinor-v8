# Generate positions from varied Stockfish-vs-itself games with random noise; label with Stockfish depth-9 eval and best move.
import chess, chess.engine, random, sys, multiprocessing as mp
SF="./sf/src/stockfish"
def worker(args):
    seed, n = args; rnd = random.Random(seed); out = []
    eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads":1,"Hash":16})
    while len(out) < n:
        b = chess.Board()
        for _ in range(rnd.randint(2,8)):
            ms=list(b.legal_moves)
            if not ms: break
            b.push(rnd.choice(ms))
        while not b.is_game_over() and b.ply() < 160 and len(out) < n:
            info = eng.analyse(b, chess.engine.Limit(depth=9))
            sc = info["score"].pov(b.turn).score(mate_score=3000); best = info.get("pv",[None])[0]
            if b.ply() >= 8 and best is not None and rnd.random() < 0.5:
                out.append(f"{b.fen()};{max(-3000,min(3000,sc))};{best.uci()}")
            mv = best if (best is not None and rnd.random() > 0.15) else rnd.choice(list(b.legal_moves))
            b.push(mv)
    eng.quit(); return out
if __name__ == "__main__":
    total=int(sys.argv[1]); W=15; per=total//W
    with mp.Pool(W) as p:
        res = p.map(worker, [(1000+i, per) for i in range(W)])
    lines=[l for r in res for l in r]; random.Random(0).shuffle(lines)
    open("data.txt","w").write("\n".join(lines)+"\n"); print(len(lines))

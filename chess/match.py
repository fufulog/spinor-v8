"""Play candidate engines against node-capped Stockfish. Usage: match.py <player> <sf_seconds_per_move> <n_openings> [workers]
Players: mat2, mat3 (material alpha-beta), astra2, astra3 (Astra v2 'both' leaf, alpha-beta), astrasoft2 (resistor-network soft search, beta=1/bit).
Each opening is played twice with colours swapped. Max 200 plies, then adjudicated by Stockfish depth 14 (|cp|>=300 decides, else draw)."""
import sys, math, random, json, chess, chess.engine, chess.pgn, multiprocessing as mp
import astra_vacancy as AV
SF = "./sf/src/stockfish"; MAT = (0,1,3,3,5,9,0); INF = 1e9
def leaf(board, kind):
    if kind == "mat": return sum(MAT[p.piece_type]*(1 if p.color==board.turn else -1) for p in board.piece_map().values())
    return AV.static(board)[4] / 1.75      # 'both' column, in pawn units (1 pawn = 1.75 bits)
def ordered(board):
    ms = list(board.legal_moves); ms.sort(key=lambda m: (not board.is_capture(m), not m.promotion)); return ms
def terminal(board):
    if board.is_checkmate(): return -INF
    if board.is_stalemate() or board.is_insufficient_material() or board.is_fifty_moves() or board.is_repetition(3): return 0.0
    return None
def ab(board, d, a, b, kind):
    t = terminal(board)
    if t is not None: return t
    if d == 0: return leaf(board, kind)
    best = -INF
    for m in ordered(board):
        board.push(m); v = -ab(board, d-1, -b, -a, kind); board.pop()
        if v > best: best = v
        if v > a: a = v
        if a >= b: break
    return best
def soft(board, d, beta, kind):
    t = terminal(board)
    if t is not None: return t
    if d == 0: return leaf(board, kind)
    vs = []
    for m in board.legal_moves:
        board.push(m); vs.append(-soft(board, d-1, beta, kind)); board.pop()
    mx = max(vs)
    if mx >= INF/2 or mx <= -INF/2: return mx
    return mx + math.log(sum(math.exp(beta*(v-mx)) for v in vs if v > -INF/2))/beta
def choose(board, player, rnd):
    kind = "mat" if player.startswith("mat") else "astra"; d = int(player[-1]); scored = []
    for m in ordered(board):
        board.push(m)
        v = -(soft(board, d-1, 1.75, kind) if "soft" in player else ab(board, d-1, -INF, INF, kind))
        board.pop(); scored.append((v, rnd.random(), m))
    return max(scored)[2]
def opening(rnd, eng):
    while True:
        b = chess.Board()
        for _ in range(rnd.randint(6, 10)): b.push(rnd.choice(list(b.legal_moves)))
        if b.is_game_over(): continue
        cp = eng.analyse(b, chess.engine.Limit(depth=12))["score"].white().score(mate_score=10000)
        if abs(cp) <= 80: return b.fen()
def game(args):
    fen, player, sf_time, ours_white, seed = args; rnd = random.Random(seed)
    eng = chess.engine.SimpleEngine.popen_uci(SF); eng.configure({"Threads": 1, "Hash": 64})
    b = chess.Board(fen); b0 = b.copy()
    while not b.is_game_over(claim_draw=True) and b.ply() < 200:
        if (b.turn == chess.WHITE) == ours_white: b.push(choose(b, player, rnd))
        else: b.push(eng.play(b, chess.engine.Limit(time=sf_time)).move)
    if b.is_game_over(claim_draw=True):
        r = b.outcome(claim_draw=True); res = 0.5 if r.winner is None else (1.0 if r.winner == ours_white else 0.0)
    else:
        cp = eng.analyse(b, chess.engine.Limit(depth=14))["score"].white().score(mate_score=10000)
        res = 0.5 if abs(cp) < 300 else (1.0 if (cp > 0) == ours_white else 0.0)
    eng.quit()
    import os
    g = chess.pgn.Game.from_board(b); g.headers["White"] = player if ours_white else "Stockfish"
    g.headers["Black"] = "Stockfish" if ours_white else player; g.headers["Result"] = {1.0: "1-0" if ours_white else "0-1", 0.0: "0-1" if ours_white else "1-0", 0.5: "1/2-1/2"}[res]
    g.headers["FEN"] = fen; g.headers["SetUp"] = "1"
    os.makedirs("games", exist_ok=True); open(f"games/{player}.pgn", "a").write(str(g) + "\n\n")
    return res
if __name__ == "__main__":
    player, sf_time, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); W = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    rnd = random.Random(42); e = chess.engine.SimpleEngine.popen_uci(SF); fens = [opening(rnd, e) for _ in range(n)]; e.quit()
    jobs = [(f, player, sf_time, w, i*2+w) for i, f in enumerate(fens) for w in (True, False)]
    with mp.Pool(W) as p: res = p.map(game, jobs)
    s = sum(res); N = len(res); p_ = s/N
    elo = -400*math.log10(1/p_-1) if 0 < p_ < 1 else (float("inf") if p_ == 1 else float("-inf"))
    out = {"player": player, "sf_time_per_move": sf_time, "games": N, "score": s, "pct": round(p_, 3), "elo_diff": round(elo, 0),
           "W": res.count(1.0), "D": res.count(0.5), "L": res.count(0.0)}
    print(json.dumps(out)); open("matches.jsonl", "a").write(json.dumps(out) + "\n")

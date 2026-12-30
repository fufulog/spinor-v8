"""Paired games using the exact 10 archived openings from v3_play.py (both colors = 20 games/pair)."""
import argparse, concurrent.futures, contextlib, json, os, pathlib, random, statistics, subprocess, sys, time
import chess, chess.engine, chess.pgn

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import match
import v3_play

HELIUM_DEPTH = H / ".build_helium" / "helium_depth"
HELIUM_SEARCH = H / ".build_helium" / "helium_search"
SF = H / "sf" / "src" / "stockfish"

FIXED = {
    "mat3": 0,
    "astra3": 1,
    "h10_nk_log": 10,
    "h11_mf_log": 11,
    "h12_mf_sw": 12,
    "h14_mf_see": 14,
}
SEARCH = {
    "mat-search": 0,
    "astra-search": 1,
    "h10-search": 10,
    "h11-search": 11,
    "h12-search": 12,
    "h13-search": 13,
    "h14-search": 14,
    "h16-search": 16,
    "h17-search": 17,
    "h18-search": 18,
    "h19-search": 19,
    "h20-search": 20,
    "h21-search": 21,
    "h22-search": 22,
    "h23-search": 23,
    "h24-search": 24,
    "h25-search": 25,
    "h26-search": 26,
}


class HDepth:
    def __init__(self):
        self.p = subprocess.Popen([str(HELIUM_DEPTH)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def close(self):
        self.p.stdin.close()
        assert self.p.wait() == 0

    def choose(self, b, label, rng):
        mode = FIXED[label]
        self.p.stdin.write(f"{mode} 3 {b.root().fen()};{' '.join(m.uci() for m in b.move_stack)}\n")
        self.p.stdin.flush()
        t = self.p.stdout.readline().split()
        if not t:
            raise RuntimeError("no result")
        scores = dict(zip(t[1::2], map(float, t[2::2])))
        legal = match.ordered(b)
        return max((round(scores[m.uci()], 11), rng.random(), m) for m in legal)[2]


def boot(stack, label):
    if label in FIXED:
        return stack.enter_context(contextlib.closing(HDepth()))
    if label == "Stockfish":
        e = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(SF)))
    else:
        e = stack.enter_context(
            chess.engine.SimpleEngine.popen_uci(str(HELIUM_SEARCH), env=dict(os.environ, HELIUM_MODE=str(SEARCH[label])))
        )
    e.configure({"Threads": 1, "Hash": 64, "Skill Level": 20, "UCI_LimitStrength": False})
    return e


def play(job):
    pair, ix, fen, white, t_sec, nodes = job
    cand, opp = pair.split(":")
    labels = {white: cand, not white: opp}
    rng = {c: random.Random(2 * ix + c) for c in (True, False)}
    b = chess.Board(fen)
    start = b.ply()
    depths = {cand: [], opp: []}
    with contextlib.ExitStack() as stack:
        players = {c: boot(stack, name) for c, name in labels.items()}
        while not b.is_game_over(claim_draw=True) and b.ply() < 200:
            e = players[b.turn]
            label = labels[b.turn]
            if label in FIXED:
                mv = e.choose(b, label, rng[b.turn])
            else:
                lim = chess.engine.Limit(nodes=nodes) if (nodes and label != "Stockfish") else chess.engine.Limit(time=t_sec)
                res = e.play(b, lim, info=chess.engine.INFO_ALL)
                mv = res.move
                if "depth" in res.info:
                    depths[label].append(res.info["depth"])
            assert mv in b.legal_moves
            b.push(mv)
        outcome = b.outcome(claim_draw=True)
        cp = None
        if outcome:
            winner = outcome.winner
            how = outcome.termination.name
        else:
            eng = players[not white] if opp == "Stockfish" else boot(stack, "Stockfish")
            cp = eng.analyse(b, chess.engine.Limit(depth=14))["score"].white().score(mate_score=10000)
            winner = None if abs(cp) < 300 else (cp > 0)
            how = "ADJUDICATED"
            if opp != "Stockfish":
                eng.quit()
        for e in players.values():
            if not isinstance(e, HDepth):
                e.quit()
    res = 0.5 if winner is None else float(winner == white)
    g = chess.pgn.Game.from_board(b)
    g.headers.update(
        Event="Helium paired", Round=str(ix + 1), White=labels[True], Black=labels[False],
        Result="1/2-1/2" if winner is None else ("1-0" if winner else "0-1"),
        FEN=fen, SetUp="1", Termination=how,
    )
    return dict(
        pair=pair, ix=ix + 1, white=white, score=res, plies=b.ply() - start,
        term=how, cp=cp, cand_d=statistics.median(depths[cand]) if depths[cand] else None,
        opp_d=statistics.median(depths[opp]) if depths[opp] else None,
    ), str(g)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", nargs="+")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--time", type=float, default=1.0)
    p.add_argument("--nodes", type=int, default=0)
    p.add_argument("--out", type=pathlib.Path, default=H / "helium_games")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    fens = v3_play.openings()
    for pair in a.pairs:
        t0 = time.time()
        jobs = [(pair, ix, fen, white, a.time, a.nodes) for ix, fen in enumerate(fens) for white in (True, False)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            res = list(pool.map(play, jobs))
        rows = [r for r, _ in res]
        pgns = [g for _, g in res]
        tag = pair.replace(":", "_vs_")
        (a.out / f"{tag}.pgn").write_text("\n\n".join(pgns) + "\n")
        (a.out / f"{tag}.json").write_text(json.dumps(rows, indent=2))
        w = sum(r["score"] == 1.0 for r in rows)
        d = sum(r["score"] == 0.5 for r in rows)
        l = sum(r["score"] == 0.0 for r in rows)
        pts = sum(r["score"] for r in rows)
        med = statistics.median(r["plies"] for r in rows)
        mx = max(r["plies"] for r in rows)
        cd = [r["cand_d"] for r in rows if r["cand_d"] is not None]
        od = [r["opp_d"] for r in rows if r["opp_d"] is not None]
        dstr = f" depth={statistics.median(cd):.1f}v{statistics.median(od):.1f}" if cd and od else ""
        print(f"{pair:28s} {w:2d}-{d:2d}-{l:2d} ({pts:4.1f}/20) med={med:5.1f} max={mx:3d}{dstr} [{time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

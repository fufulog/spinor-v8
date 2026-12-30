"""Fast paired equal-nodes (20K/move) and Stockfish (1.0s/move) match runner for helium2_bridge."""
import argparse
import concurrent.futures
import contextlib
import json
import os
import pathlib
import random
import statistics
import sys
import time
import chess
import chess.engine
import chess.pgn

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import v3_play
import helium_match as hm

H2_BIN = H / "astra4_cache" / "helium2_bridge"
A4_POWER = H / "astra4_cache" / "astra4_power_bridge"
H2_MODES = {
    "cl11_h16": 100,
    "cl11_h17": 101,
    "h16_promo": 102,
    "rscf_cf4": 103,
    "rscf_cfe": 104,
    "rscf_cf4_p": 105,
    "blend_he": 106,
    "cl11_h16_p": 107,
    "h16_cf_mid": 108,
    "h17_promo": 109,
}


def start_engine(label, cpu):
    env = os.environ.copy()
    if label == "Stockfish":
        binary = hm.SF
    elif label == "emean-search":
        binary = A4_POWER
        env["ASTRA4_MODE"] = "53"
    elif label in hm.SEARCH:
        binary = hm.HELIUM_SEARCH
        env["HELIUM_MODE"] = str(hm.SEARCH[label])
    elif label in H2_MODES:
        binary = H2_BIN
        env["HELIUM2_MODE"] = str(H2_MODES[label])
    else:
        raise ValueError(f"Unknown label: {label}")
    e = chess.engine.SimpleEngine.popen_uci(["taskset", "-c", str(cpu), str(binary)], env=env)
    e.configure({"Threads": 1, "Hash": 64, "Skill Level": 20, "UCI_LimitStrength": False})
    return e


def play_game(pair, ix, fen, white, nodes, secs, cpu):
    a, b = pair.split(":")
    labels = {white: a, not white: b}
    board = chess.Board(fen)
    start = board.ply()
    depths = {a: [], b: []}
    nps_l = {a: [], b: []}
    with contextlib.ExitStack() as stack:
        engs = {c: stack.enter_context(start_engine(lbl, cpu)) for c, lbl in labels.items()}
        while not board.is_game_over(claim_draw=True) and board.ply() < 200:
            lbl = labels[board.turn]
            eng = engs[board.turn]
            lim = chess.engine.Limit(nodes=nodes) if (nodes and lbl != "Stockfish") else chess.engine.Limit(time=secs)
            res = eng.play(board, lim, info=chess.engine.INFO_ALL)
            if "depth" in res.info:
                depths[lbl].append(res.info["depth"])
            if "nps" in res.info:
                nps_l[lbl].append(res.info["nps"])
            board.push(res.move)
        oc = board.outcome(claim_draw=True)
        cp = None
        if oc:
            winner = oc.winner
            how = oc.termination.name
        else:
            judge = engs[not white] if b == "Stockfish" else stack.enter_context(start_engine("Stockfish", cpu))
            cp = judge.analyse(board, chess.engine.Limit(depth=14))["score"].white().score(mate_score=10000)
            winner = None if abs(cp) < 300 else (cp > 0)
            how = "ADJUDICATED"
    score = 0.5 if winner is None else float(winner == white)
    return dict(
        pair=pair, opening=ix + 1, white=white, score=score, plies=board.ply() - start, how=how, cp=cp,
        depth_a=statistics.mean(depths[a]) if depths[a] else 0,
        depth_b=statistics.mean(depths[b]) if depths[b] else 0,
        nps_a=statistics.mean(nps_l[a]) if nps_l[a] else 0,
        nps_b=statistics.mean(nps_l[b]) if nps_l[b] else 0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--time", type=float, default=1.0)
    ap.add_argument("--openings", default="legacy")
    ap.add_argument("--cpus", default="14,15")
    ap.add_argument("--limit-ops", type=int, default=0)
    a = ap.parse_args()
    if a.openings == "legacy":
        starts = v3_play.openings()
    else:
        starts = pathlib.Path(a.openings).read_text().splitlines()
    if a.limit_ops:
        starts = starts[:a.limit_ops]
    cpus = [int(x) for x in a.cpus.split(",")]
    jobs = [(p, i, f, w, a.nodes, a.time) for p in a.pairs for i, f in enumerate(starts) for w in (True, False)]
    import queue
    q = queue.Queue()
    for c in cpus:
        q.put(c)
    def run_j(j):
        c = q.get()
        try:
            return play_game(*j, c)
        finally:
            q.put(c)
    t0 = time.perf_counter()
    rows = []
    with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:
        for r in pool.map(run_j, jobs):
            rows.append(r)
    out_dir = H / "astra4_evidence" / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "games.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary = {}
    for p in a.pairs:
        sub = [r for r in rows if r["pair"] == p]
        w = sum(1 for r in sub if r["score"] == 1.0)
        d = sum(1 for r in sub if r["score"] == 0.5)
        l = sum(1 for r in sub if r["score"] == 0.0)
        pts = w + 0.5 * d
        da = statistics.mean(r["depth_a"] for r in sub)
        db = statistics.mean(r["depth_b"] for r in sub)
        na = statistics.mean(r["nps_a"] for r in sub)
        nb = statistics.mean(r["nps_b"] for r in sub)
        med = statistics.median(r["plies"] for r in sub)
        summary[p] = dict(n=len(sub), wdl=[w, d, l], pts=pts, rate=pts/len(sub), med_plies=med,
                          depth_a=round(da, 2), depth_b=round(db, 2), nps_a=round(na), nps_b=round(nb))
        print(f"{p:26s} {w:2d}-{d:2d}-{l:2d} ({pts:4.1f}/{len(sub)}, {100*pts/len(sub):5.1f}%) d={da:.1f}/{db:.1f} nps={na/1e3:.0f}k/{nb/1e3:.0f}k med={med:.1f}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done in {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

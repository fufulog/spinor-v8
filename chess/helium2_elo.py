"""Calibrate absolute Chess Elo of cf3_turn (and mat-search sanity anchor)
against Stockfish UCI_LimitStrength (UCI_Elo 1320..3190) at 0.2s/move.
Fits a 1D Bradley-Terry/logistic Elo MLE with bootstrap 95% CI."""
import concurrent.futures, contextlib, json, math, os, pathlib, queue, random, statistics, sys, time
import chess, chess.engine

H = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import helium2_v3_match as m

SF_BIN = H / "sf" / "src" / "stockfish"


def start_sf(elo, cpu):
    e = chess.engine.SimpleEngine.popen_uci(["taskset", "-c", str(cpu), str(SF_BIN)])
    e.configure({
        "Threads": 1, "Hash": 64,
        "UCI_LimitStrength": True, "UCI_Elo": int(elo),
    })
    return e


def play_one(cand, sf_elo, ix, fen, white, secs, cpu):
    board = chess.Board(fen)
    start = board.ply()
    d_c, d_s = [], []
    with contextlib.ExitStack() as stack:
        ec = stack.enter_context(m.start_engine(cand, cpu))
        es = stack.enter_context(start_sf(sf_elo, cpu))
        engs = {white: ec, not white: es}
        while not board.is_game_over(claim_draw=True) and board.ply() < 200:
            res = engs[board.turn].play(board, chess.engine.Limit(time=secs), info=chess.engine.INFO_ALL)
            if "depth" in res.info:
                (d_c if board.turn == white else d_s).append(res.info["depth"])
            board.push(res.move)
        oc = board.outcome(claim_draw=True)
        cp = None
        if oc:
            winner = oc.winner
            how = oc.termination.name
        else:
            judge = stack.enter_context(m.start_engine("Stockfish", cpu))
            cp = judge.analyse(board, chess.engine.Limit(depth=14))["score"].white().score(mate_score=10000)
            winner = None if abs(cp) < 300 else (cp > 0)
            how = "ADJUDICATED"
    return dict(
        cand=cand, sf_elo=sf_elo, opening=ix + 1, white=white,
        score=0.5 if winner is None else float(winner == white),
        plies=board.ply() - start, how=how,
        med_dc=statistics.median(d_c) if d_c else 0,
        med_ds=statistics.median(d_s) if d_s else 0,
    )


def fit_elo(rows):
    # Logistic MLE: P(win) = 1 / (1 + 10^((opp - R) / 400))
    def loglik(R):
        ll = 0.0
        for r in rows:
            p = 1.0 / (1.0 + 10.0 ** ((r["sf_elo"] - R) / 400.0))
            p = min(max(p, 1e-12), 1.0 - 1e-12)
            s = r["score"]
            ll += s * math.log(p) + (1.0 - s) * math.log(1.0 - p)
        return ll

    lo, hi = 800.0, 3600.0
    for _ in range(80):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if loglik(m1) < loglik(m2):
            lo = m1
        else:
            hi = m2
    return 0.5 * (lo + hi)


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
    starts = (H / "astra4_evidence" / "openings_holdout50.txt").read_text().splitlines()[:10]
    elos = [1320, 1600, 1900, 2200, 2500, 2800, 3190]
    mat_elos = [1320, 1600, 1900, 2200, 2500]
    jobs = []
    for se in elos:
        for i, f in enumerate(starts):
            for w in (True, False):
                jobs.append(("cf3_turn", se, i, f, w, secs))
    for se in mat_elos:
        for i, f in enumerate(starts):
            for w in (True, False):
                jobs.append(("mat-search", se, i, f, w, secs))
    cpus = list(range(14))
    q = queue.Queue()
    for c in cpus:
        q.put(c)

    def run_j(j):
        c = q.get()
        try:
            return play_one(*j, c)
        finally:
            q.put(c)

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(len(cpus)) as pool:
        rows = list(pool.map(run_j, jobs))

    out_dir = H / "astra4_evidence" / "elo_calib"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "games.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    summary = {}
    for cand, levels in (("cf3_turn", elos), ("mat-search", mat_elos)):
        crows = [r for r in rows if r["cand"] == cand]
        print(f"\n=== {cand} (movetime={secs}s, 10 holdout openings x 2 colors) ===")
        by_lvl = {}
        for se in levels:
            sub = [r for r in crows if r["sf_elo"] == se]
            w = sum(1 for r in sub if r["score"] == 1.0)
            d = sum(1 for r in sub if r["score"] == 0.5)
            l = sum(1 for r in sub if r["score"] == 0.0)
            pts = w + 0.5 * d
            mdc = statistics.median(r["med_dc"] for r in sub)
            mds = statistics.median(r["med_ds"] for r in sub)
            by_lvl[str(se)] = dict(wdl=[w, d, l], pts=pts, n=len(sub), rate=pts / len(sub), med_dc=mdc, med_ds=mds)
            print(f"  vs SF {se:4d}: {w:2d}-{d:2d}-{l:2d} ({pts:4.1f}/{len(sub)}, {100*pts/len(sub):5.1f}%) md={mdc:.1f}/{mds:.1f}", flush=True)
        est = fit_elo(crows)
        # Opening-clustered bootstrap 95% CI
        rng = random.Random(42)
        groups = []
        for se in levels:
            for op in range(1, len(starts) + 1):
                groups.append([r for r in crows if r["sf_elo"] == se and r["opening"] == op])
        boots = []
        for _ in range(400):
            sample = []
            for _ in range(len(groups)):
                sample.extend(rng.choice(groups))
            boots.append(fit_elo(sample))
        boots.sort()
        ci = [boots[10], boots[389]]
        print(f"  => MLE Elo = {est:.0f} (95% CI [{ci[0]:.0f}, {ci[1]:.0f}])")
        summary[cand] = dict(elo=round(est, 1), ci=[round(ci[0], 1), round(ci[1], 1)], movetime=secs, levels=by_lvl)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDone in {time.perf_counter()-t0:.1f}s -> {out_dir}")


if __name__ == "__main__":
    main()

"""Unused paired opening set for the reply-depth test. Store accepted FENs for replay."""
import concurrent.futures,json,random,sys
from pathlib import Path
import chess,chess.engine
import match,v3_play
H=Path(__file__).resolve().parent;E=H/'astra4_evidence'
def run(j):
    k,n=j
    rng=random.Random(621470+k)
    out=[]
    with chess.engine.SimpleEngine.popen_uci(['taskset','-c',str(10+k),str(H/'sf/src/stockfish')]) as engine:
        engine.configure({'Threads':1,'Hash':64,'Skill Level':20,'UCI_LimitStrength':False})
        for _ in range(n):out.append(match.opening(rng,engine))
        engine.quit()
    return out
if __name__=='__main__':
    target=E/'openings256.txt'
    if target.exists():raise FileExistsError(target)
    seen=set((H/'v3_evidence/holdout/openings.txt').read_text().splitlines()+v3_play.openings())
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(run,[(i,66) for i in range(4)]))
    accepted=[]
    for col in zip(*rows):
        for line in col:
            if line in seen:continue
            seen.add(line);accepted.append(line)
    random.Random(45091).shuffle(accepted)
    assert len(accepted)>=256
    with target.open('x') as f:f.write('\n'.join(accepted[:256])+'\n')
    print('ready',len(accepted[:256]))

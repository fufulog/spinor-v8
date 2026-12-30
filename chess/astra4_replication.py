"""Fresh disjoint paired games and new training order for the lone positive result."""
from astra4_admit import *
from astra4_prep import H
import v3_play,match,chess.engine,random,subprocess
from concurrent.futures import ThreadPoolExecutor
import astra4_play as arena
NEW=(101,113,127,137,149,163,173,193)
def train(seed):
    train_admit((2,seed))
    prefix=f'role2_s{seed}'
    np.exp(np.load(AC/(prefix+'.npy'))).astype('<f8').tofile(D/(prefix+'.dat'))
def starts(job):
    k,core=job
    rng=random.Random(814070+k)
    results=[]
    with chess.engine.SimpleEngine.popen_uci(['taskset','-c',str(core),str(H/'sf/src/stockfish')]) as engine:
        engine.configure({'Threads':1,'Hash':64,'Skill Level':20,'UCI_LimitStrength':False})
        for _ in range(131):results.append(match.opening(rng,engine))
        engine.quit()
    print('opening stream',k,len(results),flush=True)
    return results
def prepare():
    target=E/'openings1024.txt'
    if not target.exists():
        seen=set(' '.join(s.split()[:4]) for s in v3_play.openings()+(H/'v3_evidence/holdout/openings.txt').read_text().splitlines()+(E/'openings256.txt').read_text().splitlines())
        with ThreadPoolExecutor(3) as p:rows=list(p.map(starts,[(k,[2,6,8][k%3]) for k in range(8)]))
        result=[]
        for batch in zip(*rows):
            for f in batch:
                key=' '.join(f.split()[:4])
                if key in seen:continue
                seen.add(key);result.append(f)
        random.Random(41416).shuffle(result)
        assert len(result)>=1024
        with target.open('x') as f:f.write('\n'.join(result[:1024])+'\n')
    with ProcessPoolExecutor(4) as p:list(p.map(train,NEW))
if __name__=='__main__':
    if '--play' not in sys.argv:prepare()
    else:
        arena.SEEDS=NEW
        arena.play_all(argparse.Namespace(pairs=['dual4:dual3'],out='replication',time=1.,nodes=0,
                cpus=sys.argv[2],openings='astra4_evidence/openings1024.txt'))

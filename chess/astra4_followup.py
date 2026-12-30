"""Repeat the frozen 1,024 opening bank, with model seeds shared across comparisons."""
from astra4_replication import *
def tied(seed):
    train_admit((1,seed))
    stem=f'role1_s{seed}'
    np.exp(np.load(AC/(stem+'.npy'))).astype('<f8').tofile(D/(stem+'.dat'))
if __name__=='__main__':
    if len(sys.argv)<2:
        with ProcessPoolExecutor(3) as p:list(p.map(tied,NEW))
    else:
        arena.SEEDS=NEW
        pairs={'rules':['fourth3:third3','tied4:tied3'],'limit':['dual5:dual4','dual32:dual4']}
        title=sys.argv[1]
        arena.play_all(argparse.Namespace(pairs=pairs[title],out=title,time=1.,nodes=0,
                cpus=sys.argv[2],openings='astra4_evidence/openings1024.txt'))

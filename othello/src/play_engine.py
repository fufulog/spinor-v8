"""Our engine against Edax. Usage: play_engine.py <constants> <pairs> <edax level> <million nodes per move> [solve_at]"""
import sys, time; from arena import *; import engine as E; from edax_player import Edax
name, n, level, mn = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); at = int(sys.argv[5]) if len(sys.argv) > 5 else 20
cut = float(sys.argv[6]) if len(sys.argv) > 6 else 0; law = np.load(os.path.join(ROOT, 'runs/engine', name + '_law.npy')) if cut else (0, 0, 0)
me = E.Engine(np.load(os.path.join(ROOT, 'runs/engine', name + '.npy')), mn * 1e6, at, f'{name}, {mn:g}M nodes, cut {cut:g}', cut, law); t = time.time(); match(me, Edax(level), n, seed=9301)
print(f"      {me.nodes/me.count/1e6:.2f}M nodes per move, mean search depth {np.mean(me.depth):.1f}, {time.time()-t:.0f} s", flush=True)

"""Build local field players. Reuses unmodified Stockfish search, never links NNUE evaluation."""
import argparse, concurrent.futures, pathlib, subprocess, tempfile, os
H=pathlib.Path(__file__).resolve().parent
SF=H/'sf'/'src'
BASE='attacks bitboard movegen position'.split()
SEARCH='benchmark main misc movepick search thread timeman tt uci ucioption tune syzygy/tbprobe nnue/nnue_accumulator nnue/features/k32h3 nnue/features/full_threats nnue/features/pp_3wide engine score memory'.split()
FLAGS='-std=c++20 -march=native -O3 -DNDEBUG -DUSE_AVX2 -DUSE_SSE41 -DUSE_SSSE3 -DUSE_SSE2 -DUSE_POPCNT -DUSE_PEXT -DNNUE_EMBEDDING_OFF -pthread -ffunction-sections -fdata-sections -fno-math-errno'.split()+['-I',str(SF)]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=pathlib.Path)
    p.add_argument('--objects-only',action='store_true')
    p.add_argument('--jobs',type=int,default=8)
    a=p.parse_args(); out=a.folder.resolve()
    out.mkdir(exist_ok=True)
    def build(name):
        src=(H if name.startswith('v3_') else SF)/(name+'.cpp')
        obj=out/(src.stem+'.o')
        stamp=max(src.stat().st_mtime,(H/'v3_field.h').stat().st_mtime if name.startswith('v3_') else 0.)
        if not obj.exists() or obj.stat().st_mtime<stamp:
            subprocess.run(['g++',*FLAGS,'-c',str(src),'-o',str(obj)],cwd=out,check=True)
        return obj
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(14,a.jobs)) as pool:
        objs=list(pool.map(build,BASE+SEARCH))
    if a.objects_only:return
    for name,tail,size in [('v3_depth','v3_depth',4),('v3_search','v3_bridge',len(objs))]:
        subprocess.run(['g++','-Wl,--gc-sections','-pthread','-o',out/name,build(tail),*objs[:size]],check=True,cwd=out)
        print(name,(out/name).stat().st_size,'bytes')
if __name__=='__main__':main()

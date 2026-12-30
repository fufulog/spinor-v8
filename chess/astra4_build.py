"""Build in a disposable V4-only directory. Always leave earlier environments untouched."""
import sys, pathlib, subprocess, concurrent.futures
from v3_build import SF, BASE, SEARCH, FLAGS
H=pathlib.Path(__file__).resolve().parent
D=H/'astra4_cache'
D.mkdir(exist_ok=True)
def run(*args):
    subprocess.run(list(map(str,args)),cwd=D,check=True)
def stock(name):
    src=SF/(name+'.cpp')
    obj=D/(src.stem+'.o')
    if not obj.exists() or obj.stat().st_mtime<src.stat().st_mtime:
        run('g++',*FLAGS,'-c',src,'-o',obj)
    return obj
def build(which):
    if which in ('port','span','admit','local','exact'):
        run('g++','-std=c++20','-march=native','-O3','-fno-math-errno','-fno-trapping-math','-ffp-contract=fast','-fPIC','-shared',H/('astra4_'+which+'.cpp'),'-o',D/('astra4_'+which+'.so'))
        return
    full=which in ('bridge','search','power_bridge','weighted_bridge')
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        obj=list(pool.map(stock,BASE+(SEARCH if full else [])))
    run('g++',*FLAGS,'-Wl,--gc-sections',H/('astra4_'+which+'.cpp'),*obj,'-o',D/('astra4_'+which))
if __name__=='__main__':
    for which in sys.argv[1:]:build(which)

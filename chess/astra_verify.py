"""Verify the quaternion reduction and run the two-game benchmarks locally.

Run .venv/bin/python -B astra_verify.py [--benchmark] from chess/.
Only temporary build artifacts are created. No network or chess engine process.
"""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import csv
import itertools
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import chess
from astra_vacancy import HOME,static,report
def quaternion(q):
    a,b,c,d=q
    return np.array([[a+1j*b,c+1j*d],[-c+1j*d,a-1j*b]])

def response(n, loads, edges):
    eye=np.eye(2)
    mat=np.kron(np.diag(loads),eye).astype(complex)
    for i,j,q in edges:
        I,J=slice(i*2,i*2+2),slice(j*2,j*2+2)
        mat[I,J]=quaternion(q)
        mat[J,I]=-quaternion(q).conj().T
    resp=mat[:2,:2]-mat[:2,2:] @ np.linalg.solve(mat[2:,2:],mat[2:,:2])
    ratio=np.exp(.5*(np.linalg.slogdet(mat)[1]-np.linalg.slogdet(mat[2:,2:])[1]))
    return resp,ratio

def verify():
    gen=np.random.default_rng(0)
    worst=0.
    for _ in range(500):
        n=int(gen.integers(2,26))
        loads=gen.uniform(.1,2,n)
        edges=[(int(gen.integers(j)),j,gen.normal(size=4)) for j in range(1,n)]
        # Include strictly undamped internal sites on half the trees.
        if _%2==0:
            for i,j,q in edges: loads[i]=0
        x=loads.copy()
        for i,j,q in reversed(edges): x[i]+=q@q/x[j]
        resp,r=response(n,loads,edges)
        worst=max(worst,abs(r-x[0])/x[0],np.max(abs(resp/x[0]-np.eye(2))))
    assert worst<1.e-10,worst
    print('500 trees, maximum relative error',worst)
    q=np.array([1.,0.,0.,0.])
    cyc=[(0,1,q),(1,2,q),(2,3,q)]
    z=[response(4,np.ones(4),cyc+[(3,0,s*q)])[1] for s in (1,-1)]
    print('same edge norms, one cycle, two responses',z)
    assert abs(z[1]-z[0])>0.1
    with (HOME/'fens.txt').open() as f:
        for line in itertools.islice(f,100):
            b=chess.Board(line.split(';')[0])
            np.testing.assert_allclose(static(b),static(b.mirror()),rtol=0,atol=1e-10)
    print('100 side/color reflections agree',flush=True)

def chess_report(tmp):
    for offset,n in [(0,2000),(2000,4000)]:
        with (HOME/'data.txt').open() as f:
            rows=list(itertools.islice(f,offset,offset+n))
        if offset==0: assert rows==(HOME/'fens.txt').read_text().splitlines(keepends=True)
        out=tmp/f'predictions-{offset}.csv'
        report(rows,offset,out)
        with out.open() as f:
            cases=[r for r in csv.DictReader(f) if r['score_or_move']=='move']
        for name in ('material','hard+vacancies','fixed+both'):
            diff=[r for r in cases if r['both']!=r[name]]
            print('both vs',name,'disagreements',len(diff),'correct',
                  sum(r['best']==r['both'] for r in diff),sum(r['best']==r[name] for r in diff),flush=True)
def run(args):
    print(' '.join(map(str,args)),flush=True)
    subprocess.run(args,cwd=HOME,check=True)

def benchmark():
    # Two independent single-core jobs. The driver waits while the compiler
    # or native tests run. Always join before the temporary directory closes.
    with tempfile.TemporaryDirectory(prefix='astra-check-') as folder, ThreadPoolExecutor(max_workers=1) as pool:
        tmp=Path(folder)
        static_results=pool.submit(chess_report,tmp)
        flags=['g++','-O3','-march=native','-std=c++20']
        run(flags+['astra_c4.cpp','-o',tmp/'c4'])
        run([tmp/'c4'])
        src=['sf/src/'+f+'.cpp' for f in ('attacks','position','movegen','bitboard')]
        run(flags+['-DNDEBUG','-DUSE_AVX2','-DUSE_POPCNT','-ffunction-sections',
                   '-fdata-sections','-Wl,--gc-sections','-I','sf/src',
                   'astra_loops.cpp']+src+['-o',tmp/'loops'])
        run([tmp/'loops'])
        run([tmp/'loops','-4'])
        static_results.result()
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark',action='store_true')
    args=p.parse_args()
    verify()
    if args.benchmark: benchmark()

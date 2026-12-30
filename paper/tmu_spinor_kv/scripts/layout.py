"""Evaluate competing CPU layouts on the same 1024-byte prefixes. No CUDA."""
import os,subprocess,tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
out=Path(__file__).resolve().parents[1]
test=(out.parents[1]/'microllm/data/blood_test.bin').read_bytes()
windows=[(-1,0)]+[tuple(map(int,w.split()[:2])) for w in (out/'data/windows.tsv').read_text().splitlines()]
def run(job):
    record,offset=job
    with tempfile.NamedTemporaryFile(dir=out/'build') as f:
        f.write(test[offset:offset+1024]);f.flush()
        output=subprocess.check_output(['./layout',f.name],cwd=out/'build',text=True)
    assert len(output.splitlines())==11
    return ''.join(f'{record},{offset},'+row+'\n'for row in output.splitlines())
with ThreadPoolExecutor(max_workers=min(4,os.cpu_count()or 1))as pool:
    lines=''.join(pool.map(run,windows))
(out/'data/raw/layout.csv').write_text('record,offset,layout,bytes,bit_identical,k_cos,v_cos,logit_rmse,out_l2\n'+lines)

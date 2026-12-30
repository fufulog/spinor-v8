"""Process complete trajectory partitions only. Pin every logit file by hash."""
import csv
import json
import subprocess
from study import WORK, file_hashes, validate

dest=WORK/'working'
raw=WORK/'v7'
exe=WORK/'build'/'working'

def process(w,part):
    name='val' if part=='fit' else part
    index=raw/f'{name}.{w}.csv'
    if not index.is_file():
        print('waiting for trajectory index',index,flush=True)
        return False
    with open(index) as f:
        ids=[int(r['file']) for r in csv.DictReader(f)]
    trajectories=[raw/f'{name}.{w}.{j:04d}.f32' for j in ids]
    deps=file_hashes([exe,index,raw/'origin.sha256',WORK/'memory'/'f2.64.pm',
                      f'data/blood_{name}.bin',*trajectories])
    gates=dest/f'gates.{w}.bin'
    if part!='fit':
        deps.update(file_hashes([gates]))
    stamp=dest/f'{part}.{w}.json'
    if validate(stamp,deps):
        return True
    outputs=[gates,dest/f'gates.{w}.csv'] if part=='fit' else [dest/f'{part}.{w}.csv']
    if any(p.exists() for p in outputs):
        raise RuntimeError('Untracked previous outputs. Archive before repeating.')
    subprocess.run([exe,part,str(w)],check=True)
    stamp.write_text(json.dumps(dict(inputs=deps,outputs=file_hashes(outputs)),indent=2)+'\n')
    return True

if __name__=='__main__':
    dest.mkdir(exist_ok=True)
    for w in (1024,4096):
        if process(w,'fit'):
            process(w,'val')
            process(w,'test')

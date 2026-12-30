import json,re
from r3lib import *
L=lambda f:[json.loads(l) for l in open(f)]
A=L('v15_traces.jsonl')+L('v15_new_tasks.jsonl')
diags=[t['diag'] for r in A for k in ('think_default','think_8x2','think_4x4','think_16x1') if r[k]['trace'] for t in r[k]['trace']['turns']]
a=[d for d in diags if 'assertion_failed' in d]
print('assertion diags',len(a),'| containing the word "assert " or "assert(":',sum(bool(re.search(r'assert[ (]',d)) for d in a),'| longest:',max(map(len,a)),repr(max(a,key=len)[:200]))
print('no-trace think runs:',[(r['task'],r['style'],k,r[k]['route'][:120]) for r in A for k in ('think_default','think_8x2','think_4x4','think_16x1') if not r[k]['trace']][:8])
r=next(r for r in A if r['task']=='popcount' and r['style']=='two')
for s in ('0','1000','2000'):
    o,e,rc,j=think(r['prompt'],r['dev'],('--branches','16','--rounds','1','--seed',s))
    print('seed',s,j['status'],len(j['turns']),'distinct drafts',len({t['draft'] for t in j['turns']}),hash(tuple(t['draft'] for t in j['turns']))%100000)
# does writing the test as assert(...) surface the line?
r=next(r for r in A if r['task']=='count_byte' and r['style']=='spec' and r['bench']=='tasks1')
for name,dev in (('assert x == y',r['dev']),('assert(x == y)',re.sub(r'assert (.*)$',r'assert(\1)',r['dev'],flags=re.M))):
    o,e,rc,j=think(r['prompt'],dev,('--branches','2','--rounds','2'))
    print(name,'->',[t['diag'][:160] for t in j['turns']][:4])

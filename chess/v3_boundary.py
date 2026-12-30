"""Small falsification test. Only the reference solver and test generator traverse states.
The certificate score itself uses one pass over eight lines, with no game tree."""
import itertools,functools,collections,json,sys,math
LINES=(7,56,448,73,146,292,273,84)
FULL=511
def bits(mask):
    while mask:
        x=mask&-mask
        yield x
        mask^=x
def terminal(a,b,r):
    if any(b&line==line for line in LINES):return -r
    if a|b==FULL:return 0
    return None
def cert(a,b,r):
    empty=(~(a|b))&FULL
    n=empty.bit_count()
    s=0
    for ours,theirs,m,sign in [(a,b,(n+1)//2,1),(b,a,n//2,-1)]:
        for line in LINES:
            if theirs&line:continue
            k=(line&empty).bit_count()
            # Exact combinatorial ratio. 2520 is a common denominator for C(n,k), n<=9.
            s+=sign*(2520*math.comb(m,k)//math.comb(n,k))
    return s*r
@functools.cache
def value(a,b,r):
    t=terminal(a,b,r)
    if t is not None:return t
    return max(-value(b,a|x,r) for x in bits(FULL^(a|b)))
def states(a,b,out):
    if (a,b) in out or terminal(a,b,1) is not None:return
    out.add((a,b))
    for x in bits(FULL^(a|b)):states(b,a|x,out)
def describe(a,b):
    return '/'.join(''.join('X' if a&(1<<i) else 'O' if b&(1<<i) else '.' for i in range(z,z+3)) for z in range(0,9,3))
def run(boards,r):
    # terminals score +/-1, scaled to 8*2520 for exact comparisons. 
    data=collections.defaultdict(list)
    classes=collections.defaultdict(dict)
    flipped=0
    for a,b in sorted(boards):
        actions=list(bits(FULL^(a|b)))
        truth=[-value(b,a|x,r) for x in actions]
        terminal_scores=[terminal(b,a|x,r) for x in actions]
        if max(truth)!=min(truth):
            for name,leaf in [('action',lambda a,b,r:0),('certificate',cert)]:
                scores=[-leaf(b,a|x,r) if t is None else -8*2520*t for x,t in zip(actions,terminal_scores)]
                tied=[v for v,k in zip(truth,scores) if k==max(scores)]
                stat=tied.count(max(truth))/len(tied)
                data[name].append(stat)
                if all(t is None for t in terminal_scores):
                    data['quiet_'+name].append(stat)
        if max(truth)==-value(a,b,-r) and max(truth)!=0:flipped+=1
        if all(t is None for t in terminal_scores) and a.bit_count()==b.bit_count():
            classes[a|b][max(truth)]=(describe(a,b),cert(a,b,r)/(8*2520),actions,truth)
    examples=[(v[1],v[-1]) for k,v in classes.items() if 1 in v and -1 in v]
    examples.sort(key=lambda pair: (pair[0][1]<=0 or pair[1][1]>=0,-len(pair[0][2]),pair[0][0]))
    return dict(n=len(boards),opposite_with_other_goal=flipped,n_same_support_opposites=len(examples),
                example=examples[:1],diagnostics={k:[len(a),math.fsum(a)/len(a)] for k,a in data.items()})
if __name__=='__main__':
    boards=set()
    states(0,0,boards)
    out={'ordinary':run(boards,1),'misere':run(boards,-1)}
    print(json.dumps(out))
    with open(sys.argv[1],'x') as f:json.dump(out,f,indent=2)

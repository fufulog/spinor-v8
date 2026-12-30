import random, sys
random.seed(int(sys.argv[2]) if len(sys.argv)>2 else 7)
W,H=7,6
def win(b,c,r,p):
    for dc,dr in ((1,0),(0,1),(1,1),(1,-1)):
        n=1
        for s in (1,-1):
            x,y=c+dc*s,r+dr*s
            while 0<=x<W and 0<=y<H and b[x][y]==p: n+=1; x+=dc*s; y+=dr*s
        if n>=4: return True
    return False
out=set(); N=int(sys.argv[1])
while len(out)<N:
    b=[[0]*H for _ in range(W)]; h=[0]*W; seq=""; ply=random.randint(8,24); ok=True
    for i in range(ply):
        p=1+i%2; cs=[c for c in range(W) if h[c]<H]
        c=random.choice(cs); b[c][h[c]]=p
        if win(b,c,h[c],p): ok=False; break
        h[c]+=1; seq+=str(c+1)
    if ok and len(seq)<42: out.add(seq)
print("\n".join(sorted(out)))

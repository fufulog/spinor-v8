from astra4_prep import D,E
import subprocess,json
names=['terminal','reserve','n1','n2','n3','n4','no_contact','uncontested_quiet','no_quiet','expected','octant','direction']
result={}
for line in subprocess.check_output([D/'astra4_pawn'],text=True).splitlines():
    a=line.split()
    w,h,v,n=map(int,a[:4])
    result[f'{w}x{h}']=row=dict(solved=n,value=v)
    for off in [4,8+len(names)]:
        key=a[off]
        row[key]=dict(n=int(a[off+1]),changed=int(a[off+2]),improved=int(a[off+3]),**dict(zip(names,map(float,a[off+4:off+4+len(names)]))))
    print(w,h,n,row['quiet'])
(E/'pawn.json').write_text(json.dumps(result,indent=2)+'\n')

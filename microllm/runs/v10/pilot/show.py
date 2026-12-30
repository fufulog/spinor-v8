from pathlib import Path
import csv,sys
for p in Path(sys.argv[1]).glob('cpu*.csv'):
 d=list(csv.DictReader(p.open()))
 for m in ['cat','greedy']:
  print(p.stem,m,end=' ')
  for k in sorted({a['arm'] for a in d}):
   a=[a for a in d if a['mode']==m and a['arm']==k]
   print(k,round(sum(float(r['seconds']) for r in a)/sum(int(r['n']) for r in a)*1e6,2),end=' ')
  print()

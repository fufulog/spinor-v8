import json,datetime as d,collections,os
t=json.load(open(os.path.join(os.path.dirname(__file__),'tweets.json')))
f=lambda x:d.datetime.strptime(x['at'],'%a %b %d %H:%M:%S %z %Y')
k=[x for x in t.values() if (x['user'] or '').lower()=='cirnosad' and f(x)>=d.datetime(2026,12,20,tzinfo=d.timezone.utc)]
print('all',len(t),'theirs since 12-20',len(k),sorted(collections.Counter(f(x).strftime('%m-%d %Hh') for x in k).items()))

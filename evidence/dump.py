"""Chronological transcript of their posts, with the post each one replies to or quotes."""
import json, os, datetime as d, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
t = json.load(open("tweets.json"))
f = lambda x: d.datetime.strptime(x["at"], "%a %b %d %H:%M:%S %z %Y")
since = d.datetime.fromisoformat(sys.argv[1] + "+00:00")
line = lambda x: x["text"].replace("\n", " / ")
for x in sorted((x for x in t.values() if (x["user"] or "").lower() == "cirnosad" and f(x) >= since), key=f):
    print(f"## {f(x):%m-%d %H:%M} [{x['id']}] ♥{x['likes']}")
    for k, lab in (("reply_to", "re"), ("quotes", "quoting")):
        if x[k]:
            p = t.get(x[k]); print(f"  > {lab} " + (f"@{p['user']}: {line(p)[:600]}" + (" [img]" if p["media"] else "") if p else f"[not captured {x[k]}]"))
    print("  " + line(x) + "".join(f" [img {f(x):%m%d-%H%M}_{x['id']}_{i}]" for i, _ in enumerate(x["media"])))

import json, os, subprocess, datetime as d
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("media", exist_ok=True)
for t in json.load(open("tweets.json")).values():
    at = d.datetime.strptime(t["at"], "%a %b %d %H:%M:%S %z %Y")
    if (t["user"] or "").lower() != "cirnosad" or at < d.datetime(2026,12,18,tzinfo=d.timezone.utc): continue
    for i, m in enumerate(t["media"]):
        u = m["url"]; p = f"media/{at:%m%d-%H%M}_{t['id']}_{i}{os.path.splitext(u)[1]}"
        if u.startswith("https://pbs.twimg.com/") and not os.path.exists(p): subprocess.run(["curl", "-sfL", "-A", "Mozilla/5.0", "-o", p, "--", u + "?name=large"])
print(len(os.listdir("media")))

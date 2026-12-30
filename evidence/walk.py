"""Walk the profile's latest-first search back to Dec 20, sleeping out X's rate limit."""
import collect, json, time, datetime as d
start = d.datetime(2026,12,20,tzinfo=d.timezone.utc).timestamp()
until = d.datetime(2026,12,22,2,tzinfo=d.timezone.utc).timestamp()
for n in range(12):
    collect.run(f"walk{n}", f"https://x.com/search?f=live&q=from%3Acirnosad%20since_time%3A{int(start)}%20until_time%3A{int(until)}")
    seen, limited, reset, ok = [], False, 0, 0
    for e in json.load(open(f"{collect.RAW}/walk{n}.har"))["log"]["entries"]:
        if "SearchTimeline" not in e["request"]["url"]: continue
        r = e["response"]
        if r["status"] == 429:
            limited = True
            reset = max(reset, *[int(h["value"]) for h in r["headers"] if h["name"] == "x-rate-limit-reset"], 0)
            continue
        ok += 1
        def walk(o):
            if isinstance(o, dict):
                if o.get("screen_name") is None and "full_text" in o and "created_at" in o:
                    seen.append(d.datetime.strptime(o["created_at"], "%a %b %d %H:%M:%S %z %Y").timestamp())
                for v in o.values(): walk(v)
            elif isinstance(o, list):
                for v in o: walk(v)
        walk(json.loads(r["content"].get("text") or "{}"))
    recent = [s for s in seen if start <= s < until]
    print("run", n, "pages", ok, "tweets", len(recent), "oldest", recent and d.datetime.fromtimestamp(min(recent), d.timezone.utc), "limited", limited, flush=True)
    if recent: until = min(recent)
    if limited: time.sleep(max(0, reset - time.time()) + 10)
    elif not recent or ok: break
print("done")

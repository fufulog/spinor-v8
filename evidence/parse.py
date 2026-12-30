"""Merge every tweet found in raw/*.har into tweets.json."""
import json, glob, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
tw = {}
def walk(o):
    if isinstance(o, dict):
        L = o.get("legacy")
        if o.get("rest_id") and isinstance(L, dict) and "full_text" in L:
            u = o.get("core", {}).get("user_results", {}).get("result", {})
            who = u.get("core", {}).get("screen_name") or u.get("legacy", {}).get("screen_name")
            note = o.get("note_tweet", {}).get("note_tweet_results", {}).get("result", {})
            text = note.get("text") or L["full_text"]
            urls = note.get("entity_set", {}).get("urls", []) + L.get("entities", {}).get("urls", [])
            for x in urls: text = text.replace(x.get("url", "\0"), x.get("expanded_url", ""))
            media = [{"type": m["type"], "url": m["media_url_https"], "alt": m.get("ext_alt_text")}
                     for m in L.get("extended_entities", {}).get("media", [])]
            q = o.get("quoted_status_result", {}).get("result", {})
            tw[o["rest_id"]] = dict(id=o["rest_id"], user=who, at=L["created_at"], text=text, media=media,
                reply_to=L.get("in_reply_to_status_id_str"), reply_to_user=L.get("in_reply_to_screen_name"),
                quotes=L.get("quoted_status_id_str"), conv=L.get("conversation_id_str"),
                likes=L.get("favorite_count"), replies=L.get("reply_count"),
                article=(o.get("article", {}).get("article_results", {}).get("result", {}) or {}).get("title"))
        for v in o.values(): walk(v)
    elif isinstance(o, list):
        for v in o: walk(v)
for f in glob.glob("raw/*.har"):
    for e in json.load(open(f))["log"]["entries"]:
        if "/graphql/" in e["request"]["url"]:
            t = e["response"]["content"].get("text")
            if t:
                try: walk(json.loads(t))
                except ValueError: pass
json.dump(tw, open("tweets.json", "w"), ensure_ascii=False, indent=1)

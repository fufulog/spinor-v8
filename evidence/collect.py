"""collect.py NAME URL [...]: scroll each X page, saving raw/NAME.har, until no new content."""
import os, subprocess, sys, time, json
os.environ.setdefault("ARDIA_SESSION", "korob")
RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
def ab(*a):
    return subprocess.run(["ardia", "browse", *a], capture_output=True, text=True, timeout=120).stdout
JS = "(()=>{const l=[...document.querySelectorAll('article a[href*=\"/status/\"]')].map(a=>a.getAttribute('href'));[...document.querySelectorAll('button,[role=button]')].filter(b=>/^(Show more replies|Show additional replies.*|Show replies|Retry)$/.test(b.innerText.trim())).forEach(b=>b.click());window.scrollTo(0,document.body.scrollHeight);return (l.at(-1)||'')+'|'+document.body.scrollHeight})()"
def run(name, url, max_scrolls=400):
    ab("network", "har", "start", "--content", "all")
    ab("cdp", "Emulation.setFocusEmulationEnabled", '{"enabled":true}'); ab("open", url); time.sleep(4)
    last, same = None, 0
    for i in range(max_scrolls):
        out = ab("eval", JS); time.sleep(1.5)
        key = next((l for l in out.splitlines() if l.startswith('"')), out)
        same = same + 1 if key == last else 0
        last = key
        if same >= 8: break
    ab("network", "har", "stop", f"{RAW}/{name}.har")
    print(name, "scrolls", i, os.path.getsize(f"{RAW}/{name}.har"), flush=True)
a = sys.argv[1:] if __name__ == "__main__" else []
for n, u in zip(a[::2], a[1::2]): run(n, u)

"""Generate small variants from immutable baselines, checking every splice."""
from pathlib import Path
import sys


def span(path, begin, end):
    text = Path(path).read_text()
    if text.count(begin) != 1:
        raise ValueError(f"unexpected source layout in {path}")
    start = text.index(begin)
    return text[start:text.index(end, start)]


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f"unexpected occurrences of {old!r}")
    return src.replace(old, new)


def reader():
    s = span("v9/depth.h", "static inline void bank_read9(", "static inline void depth_read9(")
    s = replace(s, "bank_read9(", "bank_read10(Hist10 *cache,")
    s = replace(s, "if(hot){", "if(!hot && r-l>32)hot=lookup10(cache,p,m);\n        if(hot){")
    return s


def step():
    # Keep reference recurrence, arithmetical order and tensor shapes verbatim.
    s = span("v8/vstream.h", "static void v_step(", "\n}")
    s = replace(s, "v_step(", "v_step10(const Projected10 *table,Pulse10 *refresh,")
    start = s.index("    if(t&&s->ridge)")
    end = s.index("    float xr[", start)
    s = s[:start] + s[end:]   # commit runs before the call or on the worker
    start = s.index("        stream_norm(xr,xi,p+u->n1")
    end = s.index("        for(int h=0;h<VH", start)
    s = s[:start] + """        if(!l && table){
            const Projected10 *e=table+tok;
            memcpy(qr,e->qr,sizeof qr);memcpy(qi,e->qi,sizeof qi);
            memcpy(kr,e->kr,sizeof kr);memcpy(ki,e->ki,sizeof ki);
            memcpy(vr,e->vr,sizeof vr);memcpy(vi,e->vi,sizeof vi);
        }else{
""" + s[start:end] + "        }\n" + s[end:]
    start = s.index("            float ctrl=p[u->ctrl_b+h]")
    end = s.index("            int off=", start)
    s = s[:start] + """            float ctrl;
            if(!l && table)ctrl=table[tok].ctrl[h];
            else{
""" + s[start:end].replace("float ctrl=", "ctrl=") + "            }\n" + s[end:]
    s = replace(s, "    if(s->ridge)for(int h=", "    if(refresh)wait10(refresh);\n    if(s->ridge)for(int h=")
    return s + "\n}"


def commit():
    # Capture the exact legacy rollback and ring kernels. A common fork is
    # required because the original made its callers synchronize the host.
    s = span("fast/fast_stream.h", "static void fast_commit_speculative(", "    int new_pos = ST->pos + A;")
    s = replace(s, "fast_commit_speculative(", "record_commit10(")
    return s + """    void *advance[] = {&E->d_pos, &A};
    launch_s(TK.advance_pos,1,1,1,advance,s);
}"""


if __name__ == "__main__":
    print({"reader": reader, "step": step, "commit": commit}[sys.argv[1]]())

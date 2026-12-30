"""Generate a loss-only extension without altering the checked V8 and V9 files."""
from pathlib import Path
out=Path("runs/v9/build")

def sub(s,marker,code):
    if s.count(marker)!=1:raise ValueError(f"missing anchor {marker!r}")
    return s.replace(marker,code)

kernel=(out/"fast_core_v.h").read_text()
kernel=sub(kernel,'#include "fast.h"','#include "fast.h"\n#include "cross.h"')
kernel=sub(kernel,"double loss_sum = 0.0;\n    for (int t = 0; t < T; t++) {","""double loss_sum = 0.0;
    double observed9[VT];
    for (int t = 0; t < T; t++) {""")
kernel=sub(kernel,"loss_sum += (double)(mx - lg[y_tgt[t]]) + log((double)sm);","""double ordinary=(double)(mx-lg[y_tgt[t]])+log((double)sm);
        loss_sum += ordinary;
        if (coupling9) observed9[t]=exp(-ordinary);""")
kernel=sub(kernel,"grad_port(g,s->dlog[t]);","if (!coupling9) grad_port(g,s->dlog[t]);")
old="if (!do_bwd) return loss_sum / ((double)T * M_LN2);"
kernel=sub(kernel,old,"""if (coupling9) {
        assert(T==FM_D);
        double responsibilities[FM_D];
        double combined=cross_loss9(x,observed9,do_bwd?responsibilities:NULL);
        loss_sum=(1.-coupling9)*loss_sum+coupling9*combined;
        if(do_bwd){
            for(int t=0;t<T;t++){
                float scale=(float)(1.-coupling9+coupling9*responsibilities[t]);
                for(int j=0;j<VVOC;j++) s->dlog[t][j]*=scale;
                grad_port(g,s->dlog[t]);
            }
        }
    }
    """+old)
(out/"cross_core_v.h").write_text(kernel)
port=(out/"port.h").read_text()
(out/"cross_port.h").write_text(sub(port,'#include "joint_core_v.h"','#include "cross_core_v.h"'))
fit=Path("v9/fit.c").read_text()
(out/"cross_fit.h").write_text(sub(fit,'#include "port.h"','#include "cross_port.h"'))
joint=Path("v9/joint.c").read_text()
(out/"cross_verify.h").write_text(joint[joint.index("static void verify_backbone"):joint.index("int main(")])

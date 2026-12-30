"""Insert a loss-only 2-state recurrence in a generated copy of the numerical core."""
from pathlib import Path
s=Path("runs/v9/build/fast_core_v.h").read_text()

def sub(old,new):
    global s
    if s.count(old)!=1:
        raise SystemExit(f"unexpected kernel anchor {old}")
    s=s.replace(old,new)

sub('#include "fast.h"','#include "fast.h"\n#include "latent.h"')
sub("double loss_sum = 0.0;\n    for (int t = 0; t < T; t++) {","""double loss_sum = 0.0;
    Event9 ev[VT];
    for (int t = 0; t < T; t++) {""")
sub("loss_sum += (double)(mx - lg[y_tgt[t]]) + log((double)sm);","""double ordinary=(double)(mx-lg[y_tgt[t]])+log((double)sm);
        loss_sum += ordinary;
        if (objective9) ev[t]=training_event(x,VT,t,y_tgt[t],exp(-ordinary));""")
sub("grad_port(g,s->dlog[t]);","if (!objective9) grad_port(g,s->dlog[t]);")
old="if (!do_bwd) return loss_sum / ((double)T * M_LN2);"
sub(old,"""if (objective9) {
        loss_sum=forward9(ev,T,NULL);
        if(do_bwd){
            double w[VT];
            smooth9(ev,T,w,objective9==STOP_GRAD);
            for(int t=0;t<T;t++){
                float scale=(float)w[t];
                for(int j=0;j<VVOC;j++) s->dlog[t][j]*=scale;
                grad_port(g,s->dlog[t]);
            }
        }
    }
    """+old)
print(s)

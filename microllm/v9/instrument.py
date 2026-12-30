"""Insert alternative laws in the archived CPU harness. Fail on source drift."""
import hashlib
from pathlib import Path

p = Path("v8/spin4_blood.c")
raw = p.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "cad7206d9fe9638783b269b193bb066fb28bbac4d1daa08ea0b69042a0b3ceca"
s = raw.decode().split("#ifndef SPIN4_LIB")[0]


def sub(a, b):
    global s
    if s.count(a) != 1:
        raise RuntimeError(f"{a!r} occurs {s.count(a)} times")
    s = s.replace(a,b)


sub("static void rot_setup(", '#include "laws.h"\nstatic void rot_setup(')
sub("""float pre[4];
                    for (int k = 0; k < 4; k++) pre[k] = (1.0f - r) * rot[k] + r * u[k];
                    vnorm_fwd(pre, rp->s[t + 1] + 4 * h, 4, &rp->sn_inv[t][h]);""",
    """reset9(rot,u,r,rp->s[t+1]+4*h,&rp->sn_inv[t][h]);""")
start = s.index("float dpre[4] = {0}, rot[4];")
end = s.index("vnorm_bwd(rp->un",start)
# Keep the original accumulation expression in the baseline branch.
# In particular GCC fuses the last multiply-add on the reset logit.
end = s.index("\n                }",end)
sub(s[start:end],"""if(law == NORMALIZED) {
                    """+s[start:end]+"""
                    } else {
                    float rot[4],du[4];
                    rqmul(tmp,qrc,rot);
                    g[rp->o_rg+v*H_SP+h]+=adjoint9(rot,rp->un[t][h],rp->rg[t][h],
                            rp->s[t+1]+4*h,rp->sn_inv[t][h],ds+4*h,drot,du);
                    vnorm_bwd(rp->un[t][h], rp->iun[t][h], du, g + rp->o_u + (v * H_SP + h) * 4, 4);
                    }""")
# A zero-initialized port is overwritten by all forward steps. Avoid clearing
# a 300+ KiB training history when the implementation reads no previous row.
sub("memset(rp, 0, sizeof *rp);", "memset(rp, 0, offsetof(RotPort, x)); rp->trace=NULL;")
sub('#include "core_v.h"', """#ifdef JOINT9
#include "joint_core_v.h"
#elif defined(FAST9)
#include "fast_core_v.h"
#else
#include "core_v.h"
#endif""")
print(s)

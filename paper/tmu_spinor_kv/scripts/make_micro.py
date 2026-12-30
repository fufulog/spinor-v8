#!/usr/bin/env python3
"""Reuse the shipped synthetic inputs, encoders, and attention code verbatim where possible."""
from pathlib import Path
out=Path(__file__).resolve().parents[1]
v=out.parents[1]/'microllm/v8'
cu=(v/'v8_bc5_kv.cu').read_text()
c=(v/'bench_bc5_kv.c').read_text()
start=cu.index('extern "C" __global__ void attn_fp16(')
sw=cu.index('extern "C" __global__ void attn_bc5_sw(')
tmu=cu.index('extern "C" __global__ void attn_bc5_tmu(')
fp=cu[start:sw].split('// 3B.')[0]
u4=fp.replace('attn_fp16(', 'fp_unroll(').replace('for (int t = warp; t < T; t += 8) {','for (int t0 = warp*4; t0 < T; t0 += 32) {\n#pragma unroll\nfor (int dy=0; dy<4; ++dy){ int t=t0+dy;').replace('    reduce_8warps_and_store(', '    }\n    reduce_8warps_and_store(')
def split(text,old,new,soft=False):
    s=text.replace(old+'(',new+'(').replace('float2 *out, int T','float *out, int T')
    s=s.replace('int h = blockIdx.x,','int sid=blockIdx.y, S=gridDim.y; int h = blockIdx.x,')
    if soft:
        s=s.replace('int by = warp; by < nby;', 'int by = warp + sid*(nby/S); by < (sid+1)*(nby/S);')
    else:
        s=s.replace('int t0 = warp * 4; t0 < T;', 'int t0 = warp*4; t0 < T;')
        assert 'int t0 = warp*4; t0 < T;' in s
        s=s.replace('int t0 = warp*4; t0 < T;', 'int t0 = warp*4 + sid*(T/S); t0 < (sid+1)*(T/S);')
    assert 'reduce_8warps_and_store(m, den, agg, out, h, warp, c);' in s
    return s.replace('reduce_8warps_and_store(m, den, agg, out, h, warp, c);','save_part(m, den, agg, out, h, sid, S, warp, c);')
device=cu+'\n'+(out/'experiments/split.cu').read_text()+'\n'+u4
device+=split(u4,'fp_unroll','split_fp16')+split(cu[tmu:],'attn_bc5_tmu','split_tmu')+split(cu[sw:tmu],'attn_bc5_sw','split_sw',True)
(out/'build/micro.cu').write_text(device)
pre=c[c.index('int main(void) {'):c.index('        const int ITERS = 50;')]
pre=pre.replace('"v8/v8_bc5_kv.cu"','"micro.cu"')
pre=pre[:pre.index('    printf("T (ctx)')]+pre[pre.index('    for (int ti = 0;'): ]
pre=pre.replace('printf("[GPU]','fprintf(stderr,"[GPU]').replace('printf("[VERIFIED]','fprintf(stderr,"[VERIFIED]')
pre=pre.replace('    for (int ti = 0;', '''    test_norm(&C,fn_enc,fn_dump,bc5_fmt,nch);
    puts("T,round,order,kernel,splits,iters,us,relL2_vs_FP16,relative_to_own_reference,absolute_vs_own_reference");
    for (int ti = 0;''')
post=c[c.index('        C.cuTexObjectDestroy(texK);'):]
(out/'build/micro_main.h').write_text(pre+'\n#include "time_loop.h"\n'+post)

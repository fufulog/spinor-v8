"""Specialize the same reference recurrence for the 4096-label files.

Use bounds checked against the observed sets. Generation keeps the immutable
training kernel and the running study frozen. Any changes to the statistical
algorithm are inherited from their one source.
"""
from pathlib import Path

def between(src,start,end):
    return src[src.index(start):src.index(end,src.index(start)+1)]
x=Path("v9/cascade.h").read_text()
y=Path("v9/compare.c").read_text()
text=between(x,"#pragma once","// Construct the DAG")+x[x.index("static double flow9"):]
text+=between(y,"enum {M_PARENT","static void graph_study9")
out=text.replace("FM_D","T7").replace("MAXARGS9","MAXSET7")
Path("runs/v9/build/longgraph.h").write_text(out)

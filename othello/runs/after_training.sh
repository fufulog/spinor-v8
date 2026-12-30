#!/bin/bash
# waits for all training, then runs the final exam one part at a time so nothing competes
cd "$(dirname "$0")/.."
while pgrep -f "src/core.py field_s0" > /dev/null || pgrep -f "src/selfplay.py" > /dev/null; do sleep 3; done
for p in core coreX paths solved coreX3; do .venv/bin/python src/final_exam.py 400 $p > runs/exam_$p.txt 2>&1; done
.venv/bin/python src/test_loops.py 200 d4_4k_n3 real32k_backup > runs/loops_others.txt 2>&1
.venv/bin/python src/final_exam.py 200 closed > runs/exam_closed.txt 2>&1
echo done > runs/exam_done.txt

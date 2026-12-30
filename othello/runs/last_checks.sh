#!/bin/bash
cd "$(dirname "$0")/.."
while [ ! -f runs/exam_done.txt ]; do sleep 3; done
.venv/bin/python src/clock_match.py > runs/exam_clock.txt 2>&1
.venv/bin/python src/latency.py > runs/latency.txt 2>&1
.venv/bin/python src/holdout.py > runs/holdout.txt 2>&1
timeout 300 src/xtree 500 > runs/xtree_2.txt 2>&1
echo finished

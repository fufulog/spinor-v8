#!/bin/bash
# after the 32K run ends: stop the old queue, run the 4K symmetric net first, then the 16K one
cd "$(dirname "$0")/../.."
while pgrep -f "selfplay.py real32k_n3" > /dev/null; do sleep 2; done
pkill -f "src/run_queue.sh 1 runs/loops"; pkill -f "xargs -P 1 -I{} bash"; pkill -f "selfplay.py d4_16k_n3"; sleep 1
for l in "d4_4k_n3 --algebra d4 --mult 8" "d4_16k_n3 --algebra d4 --mult 15"; do set -- $l; .venv/bin/python src/selfplay.py "$@" --n 3 --lr 5e-3 --total 200000 --evals 4 --out runs/loops > runs/loops/$1.log 2>&1; done

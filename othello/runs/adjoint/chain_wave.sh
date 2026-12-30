# wait for the spin-field job (PID $1), finish its games if it was cut off, then run the phase test
cd "$(dirname "$0")/../../src"
while kill -0 "$1" 2>/dev/null; do sleep 30; done
if [ "$(cat ../runs/adjoint/h2h.jsonl 2>/dev/null | wc -l)" -lt 12 ]; then
    ../.venv/bin/python adj_match.py && rm -f ../runs/adjoint/h2h.jsonl && ../.venv/bin/python adj_h2h.py
fi
../.venv/bin/python adj_wave.py run

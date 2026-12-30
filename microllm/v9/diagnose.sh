#!/usr/bin/env bash
# Replay the first sixteen updates of two locally built training executables.
# No debugger attachment and no corpus inspection. Dump only our float weights.
set -eu
base="$PWD/runs/v9"
work=$(mktemp -d "$base/audit/trace.XXXXXXXX")
echo "$work"
mkdir -p "$work/runs/v8"/{bridge,train} "$work/runs/v9/model"
for d in data memory; do ln -s "$PWD/runs/v8/$d" "$work/runs/v8/$d"; done
cd "$work"
cat >check.gdb <<'EOF'
set pagination off
set confirm off
set debuginfod enabled off
set disable-randomization off
set environment OMP_NUM_THREADS 6
break *init_smodel if $rdx==42
run
set $weights=$rsi
break GOMP_parallel
set $n=0
commands
silent
  append binary memory weights.f32 $weights $weights+959668
set $n=$n+1
if $n>16
  quit
end
continue
end
continue
EOF
new=${1:-fitA}
for exe in refit "$new";do
  args=''
  if [ "$exe" = "$new" ];then args="norm 42";fi
  timeout 25s gdb -nx -batch -x check.gdb --args "$base/build/$exe" $args > "$exe.log"
  mv weights.f32 "$exe.f32"
done
cd - >/dev/null
OPENBLAS_NUM_THREADS=1 uv run --no-project --offline --python 3.12 --with numpy==2.5.5 python - "$work" "$new" <<'EOF'
import sys
import numpy as np
x,y = [np.fromfile(f"{sys.argv[1]}/{k}.f32","<f4").reshape(17,-1) for k in ("refit",sys.argv[2])]
for j,d in enumerate(abs(x-y)):
    print("step", j,"changed",np.count_nonzero(d),"max",d.max(),"at",d.argmax())
EOF

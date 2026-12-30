#!/usr/bin/env bash
# Hash each pre-update weight vector in a newly launched local run.
set -eu
base="$PWD/runs/v9"
work=$(mktemp -d "$base/audit/trajectory.XXXXXXXX")
echo "$work"
mkdir -p "$work/runs/v8"/{bridge,train} "$work/runs/v9/model"
for d in data memory; do ln -s "$PWD/runs/v8/$d" "$work/runs/v8/$d"; done
cd "$work"
cat >check.gdb <<'EOF'
set pagination off
set confirm off
set debuginfod enabled off
set disable-randomization off
set print thread-events off
set environment OMP_WAIT_POLICY PASSIVE
break *init_smodel if $rdx==42
run
set $weights=$rsi
break GOMP_parallel
python
import hashlib,gdb
weights=int(gdb.parse_and_eval("$weights"))
out=open("trace.csv","w")
for step in range(1000):
    gdb.execute('continue',to_string=True)
    a=gdb.selected_inferior().read_memory(weights,959668)
    out.write(str(step)+","+hashlib.sha256(a).hexdigest()+"\n")
    out.flush()
out.close()
end
quit
EOF
run_one(){
  local exe=$1
  shift
  timeout 300s gdb -nx -batch -x check.gdb --args "$base/build/$exe" "$@" > "$exe.log"
  mv trace.csv "$exe.csv"
}
run_one refit
run_one fitA norm 42
paste refit.csv fitA.csv|awk '$1!=$2{print "first different",NR-1;exit}'

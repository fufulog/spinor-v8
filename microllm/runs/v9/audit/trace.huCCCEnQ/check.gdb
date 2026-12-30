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
end
set $n=$n+1
if $n>16
  quit
end
continue
end
continue

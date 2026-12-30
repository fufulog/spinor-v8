set pagination off
set confirm off
set debuginfod enabled off
set disable-randomization off
set environment OMP_NUM_THREADS 1
break *init_smodel if $rdx==42
run
set $weights=$rsi
break *seq_fwd_bwd
set $n=0
commands
silent
if $n%16 ==0
  if $rsi != $weights
     echo bad pointer\n
     quit 1
  end
  append binary memory weights.f32 $weights $weights+959668
end
set $n=$n+1
if $n>128
  quit
end
continue
end
continue

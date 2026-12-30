#!/bin/bash
cd "$(dirname "$0")"; E=${E:-3}
run(){ .venv/bin/python train2.py "$1" 16 $E "$2" 3 2 > "log3_$2.txt" 2>&1; }
run dirac:mink_t-:leap leap_mink_tminus &
run dirac:mink_t+:leap leap_mink_tplus &
run dirac:eucl+:leap leap_eucl_plus &
run dirac:eucl-:leap leap_eucl_minus &
run dirac:mink_t-:cfl cfl_mink_tminus &
run dirac:eucl+:cfl cfl_eucl_plus &
wait; echo ALLDONE

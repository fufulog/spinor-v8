#!/bin/bash
cd "$(dirname "$0")"; E=${E:-3}
run(){ .venv/bin/python train2.py "$1" "$2" $E "$3" 3 2 > "log3_$3.txt" 2>&1; }
run dirac:mink_t- 16 dirac_mink_tminus &
run dirac:mink_t+ 16 dirac_mink_tplus &
run dirac:eucl+ 16 dirac_eucl_plus &
run dirac:eucl- 16 dirac_eucl_minus &
run generic:mink_t- 6 generic_mink &
run generic:eucl+ 6 generic_eucl &
run local 16 local &
wait; echo ALLDONE

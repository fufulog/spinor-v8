from referee import *; from analytic import *
import sys
for label, file in ([("match-like positions", MATCH)] if "match" in sys.argv else [("messy positions", FILE)]):
    R = Referee(file=file); print("==", label, len(R.P))
    for d in (1, 2, 3, 4, 6, 8, 12, 20, 130): R.line(f"kinetic action, {d} plies", R.values(-free_energy(R.cP, R.cO, d, 0)))
    R.line("end-of-game log-odds only", R.values(-free_energy(R.cP, R.cO, 130, 1)))
    R.line("full free energy (action + end)", R.values(-free_energy(R.cP, R.cO, 130, 2)))
    R.line("kinetic final discs", R.values(-kinetic(R.cP, R.cO)))

import ctypes, os
import numpy as np
from arena import HERE, u64p, f64p
al = ctypes.CDLL(os.path.join(HERE, "libanalytic.so"))
def kinetic(P, O):
    v = np.empty(len(P)); al.an_kinetic(len(P), u64p(P), u64p(O), f64p(v)); return v
def playouts(P, O, games, seed=1):
    d, w = np.empty(len(P)), np.empty(len(P))
    al.an_playouts(len(P), u64p(P), u64p(O), games, ctypes.c_uint64(seed), f64p(d), f64p(w)); return d, w
def free_energy(P, O, plies=130, part=2):
    v = np.empty(len(P)); al.an_free_energy(len(P), u64p(P), u64p(O), plies, part, f64p(v)); return v
def action_playouts(P, O, games, seed=1):
    a, b = np.empty(len(P)), np.empty(len(P))
    al.an_action_playouts(len(P), u64p(P), u64p(O), games, ctypes.c_uint64(seed), f64p(a), f64p(b)); return a, b
def conductance_free(P, O, depth):
    v = np.empty(len(P)); al.an_conductance_free(len(P), u64p(P), u64p(O), depth, f64p(v)); return v

from arena import ValuePlayer
class FreeEnergy(ValuePlayer):
    """Plays the move whose resulting position has the lowest free energy for the opponent."""
    def __init__(self, depth=0):
        name = "free energy, 1 ply" if depth == 0 else f"free energy under X d{depth+1}"
        # -1/X would tie won positions; log keeps the order and maps 0 / inf to -inf / inf.
        super().__init__(lambda P, O: np.nan_to_num(np.log(conductance_free(P, O, depth)), posinf=90, neginf=-90), name)

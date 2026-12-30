"""Edax as an opponent at a chosen level (its own search and its own 13.95 MB evaluation file)."""
import os, subprocess, tempfile
import numpy as np
from arena import ROOT, Player
EXE, EVAL = os.path.join(ROOT, "opponents/edax/edax_batch"), os.path.join(ROOT, "opponents/edax/data/eval.dat")
class Edax(Player):
    def __init__(self, level, workers=8): self.level, self.workers, self.name = level, workers, f"Edax level {level}"
    def moves(self, P, O, game):
        with tempfile.TemporaryDirectory() as d:
            np.stack([P, O], 1).astype(np.uint64).tofile(d + "/in")
            subprocess.run([EXE, str(self.level), str(self.workers), d + "/in", d + "/out", EVAL], check=True, stdout=subprocess.DEVNULL)
            return np.fromfile(d + "/out", np.int8).reshape(-1, 2)[:, 1].copy()

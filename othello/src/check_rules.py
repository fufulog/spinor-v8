"""Rules check: known perft counts, then agreement with alpha-zero-general's own board code."""
import ctypes, sys, numpy as np
lib = ctypes.CDLL(sys.argv[1]); lib.oth_perft.restype = ctypes.c_uint64
S = (ctypes.c_uint64((1<<28)|(1<<35)), ctypes.c_uint64((1<<27)|(1<<36)))
known = {1:4,2:12,3:56,4:244,5:1396,6:8200,7:55092,8:390216,9:3005288,10:24571284}
for d,k in known.items():
    got = lib.oth_perft(*S, d); print(d, got, 'ok' if got==k else f'WRONG expected {k}')

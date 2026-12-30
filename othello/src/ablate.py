from duel_consts import *
b = table(np.load(D + "/b.npy")); th = table(np.load(D + "/theory_X.npy")) * ((64 - em) / 4)[:, None]
own = [4, 5, 8, 13, 14, 15, 16, 17]                                     # corner, C, X, X|open, C|open, anchored, corner access
mix = th.copy(); mix[:, own] = b[:, own]; mix[:, 18] = b[:, 18]
only = b.copy(); only[:, own] = 0; nomob = b.copy(); nomob[:, :4] = 0; small = b.copy(); small[:, [6, 7, 9, 10, 11, 12]] = 0
play({"133 solved constants": b, "theory alone": th, "theory + solved corner part": mix, "solved, no corner part": only, "solved, no mobility part": nomob, "solved, no plain squares": small})

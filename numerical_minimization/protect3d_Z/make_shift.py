"""part283 : champ deplace P + t*u (u = colonne c de vec.npy, norme L2 = 1), sauve en float64. usage : python make_shift.py champ.npy vec.npy col t out.npy"""
import sys, numpy as np
P = np.load(sys.argv[1]).astype(np.float64)
u = np.array(np.load(sys.argv[2], mmap_mode="r")[:, int(sys.argv[3])], dtype=np.float64).reshape(P.shape)
u /= np.linalg.norm(u); t = float(sys.argv[4])
np.save(sys.argv[5], P + t * u)
print("shift t=%g  rms(t u)=%.3e  dtype entree %s" % (t, float(np.sqrt(np.mean((t * u) ** 2))), np.load(sys.argv[1], mmap_mode="r").dtype))

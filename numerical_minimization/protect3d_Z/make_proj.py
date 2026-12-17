"""part283 : proj.npy = [colonnes de sym.npy (6), colonne c de vec.npy] en float32 pour newton_raffine3 --proj. usage : python make_proj.py sym.npy vec.npy col out.npy"""
import sys, numpy as np
S = np.load(sys.argv[1]).astype(np.float64)
v = np.array(np.load(sys.argv[2], mmap_mode="r")[:, int(sys.argv[3])], dtype=np.float64)
np.save(sys.argv[4], np.hstack([S, v[:, None]]).astype(np.float32)); print("proj.npy", S.shape[1] + 1, "colonnes")

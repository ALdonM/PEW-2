"""part247 : cube central N=96 d'un noeud relaxe N=128 (boite L48 au lieu de L64). usage : python crop_noeud.py in.npy out.npy"""
import sys, numpy as np
P = np.load(sys.argv[1]); n = P.shape[1]; m = 96; a = (n - m) // 2
Q = np.ascontiguousarray(P[:, a:a + m, a:a + m, a:a + m]); np.save(sys.argv[2], Q)
print('crop', P.shape, '->', Q.shape, 'bord max |phi-vide| =', float(np.abs(Q[:, 0] - np.array([1, 0, 0, 0])[:, None, None]).max()))

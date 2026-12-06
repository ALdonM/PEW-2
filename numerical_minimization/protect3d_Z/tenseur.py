"""part252 : tenseur de moments complet de la densite de Faddeev f (meme f que trace_mesure.py), autour de son centroide.
usage : python tenseur.py champ.npy --h 0.5 [--moitiees] ; sortie : valeurs propres (rms principaux), vecteurs propres, tenseur 3x3.
--moitiees : tenseur separe pour x<0 et x>0 (paire : un noeud de chaque cote)."""
import argparse
import numpy as np
from halo_mesure import densities
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3); ap.add_argument("--nu", type=float, default=0.0)
ap.add_argument("--moitiees", action="store_true")
a = ap.parse_args()
P = np.load(a.champ).astype(np.float64)
N = P.shape[1]
f = np.asarray(densities(P, a.h, a.mu, a.e0, a.d2, a.nu)[1])
x1 = (np.arange(N) - N / 2 + 0.5) * a.h
X = np.meshgrid(x1, x1, x1, indexing="ij")


def tens(w, nom):
    s = w.sum()
    c = np.array([(w * X[i]).sum() / s for i in range(3)])
    T = np.array([[(w * (X[i] - c[i]) * (X[j] - c[j])).sum() / s for j in range(3)] for i in range(3)])
    v, U = np.linalg.eigh(T)
    print(f"TENSEUR {nom} centre {np.round(c, 3).tolist()} rms_principaux {np.round(np.sqrt(v), 4).tolist()}")
    for k in range(3):
        print(f"  axe{k} rms {np.sqrt(v[k]):.4f} direction (x,y,z) {np.round(U[:, k], 3).tolist()}")
    print("  T", np.round(T, 4).tolist())


tens(f, "total")
if a.moitiees:
    tens(f * (X[0] < 0), "x<0")
    tens(f * (X[0] > 0), "x>0")

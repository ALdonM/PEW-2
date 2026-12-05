"""part249 : perturbations de l'etat lie de charge 2 avant relaxation libre.
usage : python perturbe.py champ.npy --mode ctl|stx|sqx|sty|bruit --f 1.15 --amp 0.08 --seed 1 --h 0.5 --out depart.npy
stx/sqx/sty : dilatation du champ d'un facteur f le long de x (sqx : f<1) ou y, autour du centre (interpolation cubique, periodique).
bruit : bruit gaussien lisse (longueur 1,5), ecart type amp par composante, enveloppe exp(-(r/env)^2), env=8 par defaut, centree sur le barycentre de |Z-vide|^2."""
import argparse
import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter

ap = argparse.ArgumentParser()
ap.add_argument("champ")
ap.add_argument("--mode", required=True, choices=["ctl", "stx", "sqx", "sty", "bruit"])
ap.add_argument("--f", type=float, default=1.0)
ap.add_argument("--amp", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--env", type=float, default=8.0)
ap.add_argument("--h", type=float, default=0.5)
ap.add_argument("--out", required=True)
a = ap.parse_args()
P = np.load(a.champ).astype(np.float64)
N = P.shape[1]
vac = np.zeros_like(P)
vac[0] = 1
w = ((P - vac) ** 2).sum(0)
x1 = np.arange(N)
c = np.array([(w.sum(axis=tuple(i for i in range(3) if i != ax)) * x1).sum() / w.sum() for ax in range(3)])
if a.mode in ("stx", "sqx", "sty"):
    ax = 1 if a.mode == "sty" else 0
    m = np.ones(3)
    m[ax] = 1.0 / a.f            # coordonnee d'entree = c + (x - c)/f
    Q = np.stack([affine_transform(P[i], np.diag(m), offset=c - m * c, order=3, mode="grid-wrap") for i in range(4)])
elif a.mode == "bruit":
    rng = np.random.default_rng(a.seed)
    X = np.meshgrid(*[(x1 - c[i]) * a.h for i in range(3)], indexing="ij")
    env = np.exp(-(X[0] ** 2 + X[1] ** 2 + X[2] ** 2) / a.env ** 2)
    Q = P.copy()
    for i in range(4):
        n = gaussian_filter(rng.standard_normal((N, N, N)), 1.5 / a.h, mode="wrap")
        Q[i] += a.amp * env * n / n.std()
else:
    Q = P
print("perturbation", a.mode, a.f, a.amp, a.seed, "centre (mailles)", c.round(2), "ecart max", float(np.abs(Q - P).max()), "rho_min", float(np.sqrt((Q ** 2).sum(0)).min()))
np.save(a.out, Q.astype(np.float32))

"""part246 : mesure d'une paire relaxee sous piege harmonique sur f (halo_relax_pen.py --trap x0,kappa). Sortie : energie physique (sans piege), E_int, centroides XA (x<0) et XB (x>0) de la densite de Faddeev, force du piege sur chaque noeud, force d'interaction = - force du piege (equilibre), charge exacte.
F_int(B) = + h^3 sum_{x>0} f * dU/dx , U = kappa (|x|-x0)^2 (>0 : repulsion). usage : python paire_pen_mesure.py paire.npy --seul noeud.npy --x0 8 --kappa 0.05 --nu 0 --tag T --out T.json"""
import argparse, json, numpy as np
from halo_mesure import densities
ap = argparse.ArgumentParser()
ap.add_argument('champ'); ap.add_argument('--seul', required=True); ap.add_argument('--x0', type=float, required=True); ap.add_argument('--kappa', type=float, required=True)
ap.add_argument('--h', type=float, default=0.5); ap.add_argument('--mu', type=float, default=0.375); ap.add_argument('--e0', type=float, default=0.25); ap.add_argument('--d2', type=float, default=1e-3)
ap.add_argument('--nu', type=float, default=0.0); ap.add_argument('--tag', default=''); ap.add_argument('--out', default='')
a = ap.parse_args()
evac = a.mu**2 * (1.0 / (1.0 + a.d2) - 1.0)
def tot(phi):
    e2, e4, eV, rho, Th, j = densities(phi, a.h, a.mu, a.e0, a.d2, a.nu)
    return e2, np.asarray(e4), eV, rho
P = np.load(a.champ); N = P.shape[1]; e2, f, eV, rho = tot(P)
Ep = float(e2.sum() + f.sum() + (eV - evac).sum()) * a.h**3
S = np.load(a.seul); s2, sf, sV, sr = tot(S); Es = float(s2.sum() + sf.sum() + (sV - evac).sum()) * a.h**3
x = ((np.arange(N) - N / 2 + 0.5) * a.h)[:, None, None]
U = a.kappa * (np.abs(x) - a.x0)**2; dU = 2 * a.kappa * (np.abs(x) - a.x0) * np.sign(x)
mA, mB = (x < 0) * np.ones_like(f), (x > 0) * np.ones_like(f)
XA = float((f * x * mA).sum() / (f * mA).sum()); XB = float((f * x * mB).sum() / (f * mB).sum())
FB = float((f * dU * mB).sum() * a.h**3); FA = float(-(f * dU * mA).sum() * a.h**3)   # force d'interaction sur B (+x) et sur A (-x) ; >0 : repulsion (U' analytique)
Uc = lambda xx: a.kappa * (np.abs(xx) - a.x0)**2
dUc = (Uc(x + a.h) - Uc(x - a.h)) / (2 * a.h)   # derivee centree sur reseau (exacte pour le gradient discret)
FBc = float((f * dUc * mB).sum() * a.h**3); FAc = float(-(f * dUc * mA).sum() * a.h**3)
f_mid = float((f * (np.abs(x) < 0.5)).sum() * a.h**3)   # densite de Faddeev au plan median (|x|<0,5) : mesure de l'erreur du coude
Etrap = float((f * U).sum() * a.h**3)
try:
    import degre; Q = float(degre.degree(P))
except Exception as ex: Q = None
r = dict(tag=a.tag, E_phys=Ep, E_seul=Es, E_int=Ep - 2 * Es, E_trap=Etrap, XA=XA, XB=XB, D=XB - XA, F_int_B=FB, F_int_A=FA, F_int_B_centree=FBc, F_int_A_centree=FAc, diag_FA_FB=abs(FA - FB), diag_FA_FB_centree=abs(FAc - FBc), f_mid=f_mid, Q=Q, rho_min=float(rho.min()), x0=a.x0, kappa=a.kappa)
print(json.dumps(r))
if a.out: json.dump(r, open(a.out, 'w'), indent=1)

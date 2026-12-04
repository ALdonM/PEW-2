"""part249 : mesure d'un champ (memes definitions que paire_pen_mesure.py), appelee pendant la relaxation. Ajoute les rayons rms (x, y, z) de la densite de Faddeev."""
import numpy as np
from halo_mesure import densities


def mesure(P, h, mu, e0, d2, nu, x0, kappa):
    N = P.shape[1]
    evac = mu ** 2 * (1.0 / (1.0 + d2) - 1.0)
    e2, f, eV, rho = densities(P, h, mu, e0, d2, nu)[:4]
    f = np.asarray(f)
    Ep = float(e2.sum() + f.sum() + (eV - evac).sum()) * h ** 3
    x1 = (np.arange(N) - N / 2 + 0.5) * h
    x = x1[:, None, None]
    U = kappa * (np.abs(x) - x0) ** 2
    dU = 2 * kappa * (np.abs(x) - x0) * np.sign(x)
    fx = f.sum(axis=(1, 2))
    mA, mB = x1 < 0, x1 > 0
    XA = float((fx * x1)[mA].sum() / fx[mA].sum())
    XB = float((fx * x1)[mB].sum() / fx[mB].sum())
    d = dU.ravel()
    FB = float((fx * d)[mB].sum() * h ** 3)
    FA = float(-(fx * d)[mA].sum() * h ** 3)
    tot = f.sum()
    rms = []
    for ax in range(3):
        m = f.sum(axis=tuple(i for i in range(3) if i != ax))
        c = (m * x1).sum() / tot
        rms.append(float(np.sqrt((m * (x1 - c) ** 2).sum() / tot)))
    return dict(E_phys=Ep, E_trap=float((f * U).sum() * h ** 3), XA=XA, XB=XB, D=XB - XA, F_int_B=FB, F_int_A=FA,
                rms_x=rms[0], rms_y=rms[1], rms_z=rms[2], rho_min=float(rho.min()))

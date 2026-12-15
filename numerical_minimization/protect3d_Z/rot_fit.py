"""part277 : alignement fin d'un champ B sur A : apres l'operation discrete + translation entiere (y,z) de compare_champs.py (x impose 0), ajuste par Nelder-Mead une rotation CONTINUE autour de l'axe x (angle alpha, centre (cy,cz) en indices) de B (interpolation spline cubique, bord periodique), avec U(2) global resolu a chaque evaluation (Procrustes : U = u vh, M = sum A conj(B)^T). Rotation = changement de coordonnees seulement (champ scalaire, composantes inchangees).
usage : python rot_fit.py A.npy B.npy --out fit.json --save B_aligne.npy [--alpha0 0.175] [--maxfev 120]"""
import argparse, json, time
import numpy as np
from scipy.ndimage import affine_transform
from scipy.optimize import minimize
ap = argparse.ArgumentParser()
ap.add_argument("A"); ap.add_argument("B"); ap.add_argument("--out", required=True); ap.add_argument("--save", required=True)
ap.add_argument("--alpha0", type=float, default=0.1); ap.add_argument("--maxfev", type=int, default=120); ap.add_argument("--order", type=int, default=3)
a = ap.parse_args()
A = np.load(a.A).astype(np.float64); B0 = np.load(a.B).astype(np.float64); N = A.shape[1]
cplx = lambda P: np.stack([P[0] + 1j * P[1], P[2] + 1j * P[3]])
real = lambda Z: np.stack([Z[0].real, Z[0].imag, Z[1].real, Z[1].imag])
ZA = cplx(A); ZB0 = cplx(B0); nA = float((np.abs(ZA) ** 2).sum()); nB = float((np.abs(ZB0) ** 2).sum())
FA = np.stack([np.fft.fftn(ZA[i]) for i in range(2)])
def apply(Z, fx, k, fy):
    Z = Z.copy()
    if fx: Z = Z[:, ::-1, :, :]
    if fy: Z = Z[:, :, ::-1, :]
    return np.rot90(Z, k, axes=(2, 3)) if k else Z
def nuc(M):
    f2 = (np.abs(M) ** 2).sum(axis=(0, 1)); det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return np.sqrt(f2 + 2 * np.abs(det))
best = None
for fx in (False, True):
    for k in range(4):
        for fy in (False, True):
            ZB = np.ascontiguousarray(apply(ZB0, fx, k, fy)); FB = np.stack([np.fft.fftn(ZB[i]) for i in range(2)])
            M = np.empty((2, 2, N, N, N), dtype=complex)
            for i in range(2):
                for j in range(2): M[i, j] = np.fft.ifftn(FA[i] * np.conj(FB[j]))
            d2 = nA + nB - 2 * nuc(M); d2[1:] = np.inf
            idx = np.unravel_index(int(np.argmin(d2)), d2.shape)
            if best is None or d2[idx] < best[0]: best = (d2[idx], (fx, k, fy), idx, ZB)
d2, op, idx, ZB = best
Zs = np.roll(ZB, shift=list(idx), axis=(1, 2, 3))   # signe +1 (verifie par compare_champs : dist explicite)
def procrustes(Zr):
    M = np.einsum("ixyz,jxyz->ij", ZA, np.conj(Zr)); u, s, vh = np.linalg.svd(M); U = u @ vh
    return np.einsum("ij,jxyz->ixyz", U, Zr), U
Zt0, _ = procrustes(Zs); dist0 = float(np.sqrt((np.abs(ZA - Zt0) ** 2).sum() / nA))
c0 = (N - 1) / 2.0
def rotate(Z, alpha, cy, cz):
    ca, sa = np.cos(alpha), np.sin(alpha)
    mat = np.eye(3); mat[1, 1] = ca; mat[1, 2] = -sa; mat[2, 1] = sa; mat[2, 2] = ca
    ctr = np.array([0.0, c0 + cy, c0 + cz]); off = ctr - mat @ ctr
    out = np.empty_like(Z)
    for i in range(2):
        out[i] = affine_transform(Z[i].real, mat, offset=off, order=a.order, mode="grid-wrap") + 1j * affine_transform(Z[i].imag, mat, offset=off, order=a.order, mode="grid-wrap")
    return out
def f(p):
    Zr = rotate(Zs, *p); Zt, _ = procrustes(Zr)
    return float(np.sqrt((np.abs(ZA - Zt) ** 2).sum() / nA))
t0 = time.time(); runs = []
for sg in (1, -1):
    x0 = np.array([sg * a.alpha0, 0.0, 0.0])
    r = minimize(f, x0, method="Nelder-Mead", options=dict(maxfev=a.maxfev, xatol=1e-4, fatol=1e-7, initial_simplex=np.array([x0, x0 + [0.02, 0, 0], x0 + [0, 1.0, 0], x0 + [0, 0, 1.0]])))
    runs.append(dict(signe=sg, alpha=float(r.x[0]), cy=float(r.x[1]), cz=float(r.x[2]), dist_rel=float(r.fun), nfev=int(r.nfev), t=time.time() - t0)); print(runs[-1], flush=True)
bst = min(runs, key=lambda r: r["dist_rel"])
Zr = rotate(Zs, bst["alpha"], bst["cy"], bst["cz"]); Zt, U = procrustes(Zr)
dif = np.abs(ZA - Zt) ** 2
vac = np.zeros_like(ZA); vac[0] = 1.0
core = (np.abs(ZA - vac) ** 2).sum(0) > 0.01
out = dict(A=a.A, B=a.B, op=dict(fx=op[0], rot90=op[1], fy=op[2], shift=[int(v) for v in idx]), dist_rel_discret=dist0, essais=runs, meilleur=bst,
           alpha_deg=float(np.degrees(bst["alpha"])), dist_rel_apres=float(np.sqrt(dif.sum() / nA)),
           dist_rel_coeur_apres=float(np.sqrt(dif[:, core].sum() / (np.abs(ZA - vac)[:, core] ** 2).sum())), dist_max_site=float(np.sqrt(dif.sum(0)).max()),
           U=[[complex(v).real, complex(v).imag] for v in U.ravel()], controle_interp_alpha0=f(np.array([0.0, 0.0, 0.0])))
json.dump(out, open(a.out, "w"), indent=1); np.save(a.save, real(Zt)); print(json.dumps({k: v for k, v in out.items() if k != "essais"}, indent=1))

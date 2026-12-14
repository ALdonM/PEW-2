"""part274 : distance entre deux champs Z (4,N,N,N) modulo les symetries de l'energie : U(2) global sur (Z1,Z2), translations periodiques en y,z (PAS en x : le piege depend de x ; la version x libre est donnee en diagnostic), et 16 operations discretes qui preservent le piege (x->+-x, rotations/reflexions de 90 deg dans le plan (y,z)).
Pour chaque operation g : correlation croisee FFT M(s)=sum_x A_i(x) conj(gB_j(x-s)) (2x2 complexe), distance^2(s) = |A|^2+|B|^2-2*(norme nucleaire M(s)), norme nucleaire = sqrt(|M|_F^2+2|det M|). Verification : distance recalculee explicitement avec la translation et la matrice unitaire optimales.
usage : python compare_champs.py A.npy B.npy --out cmp.json [--nom A,B]"""
import argparse, json, itertools
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("A"); ap.add_argument("B"); ap.add_argument("--out", required=True)
a = ap.parse_args()
A = np.load(a.A).astype(np.float64); B0 = np.load(a.B).astype(np.float64)
N = A.shape[1]
def cplx(P): return np.stack([P[0] + 1j * P[1], P[2] + 1j * P[3]])
def real(Z): return np.stack([Z[0].real, Z[0].imag, Z[1].real, Z[1].imag])
ZA = cplx(A)
nA = float((np.abs(ZA) ** 2).sum()); vac = np.zeros_like(ZA); vac[0] = 1.0
core = (np.abs(ZA - vac) ** 2).sum(0) > 0.01
FA = np.stack([np.fft.fftn(ZA[i]) for i in range(2)])
def ops():
    for fx in (False, True):
        for k in range(4):
            for fy in (False, True):
                yield fx, k, fy
def apply(Z, fx, k, fy):
    Z = Z.copy()
    if fx: Z = Z[:, ::-1, :, :]
    if fy: Z = Z[:, :, ::-1, :]
    return np.rot90(Z, k, axes=(2, 3)) if k else Z
def nuc(M):
    f2 = (np.abs(M) ** 2).sum(axis=(0, 1)); det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
    return np.sqrt(f2 + 2 * np.abs(det))
def unitary(Mb):
    u, s, vh = np.linalg.svd(Mb); return u @ vh
res = []; best = None
ZB0 = cplx(B0); nB = float((np.abs(ZB0) ** 2).sum())
for (fx, k, fy) in ops():
    ZB = np.ascontiguousarray(apply(ZB0, fx, k, fy))
    FB = np.stack([np.fft.fftn(ZB[i]) for i in range(2)])
    M = np.empty((2, 2, N, N, N), dtype=complex)
    for i in range(2):
        for j in range(2):
            M[i, j] = np.fft.ifftn(FA[i] * np.conj(FB[j]))
    nu = nuc(M); d2f = nA + nB - 2 * nu
    idxf = np.unravel_index(int(np.argmin(d2f)), d2f.shape)
    d2 = d2f.copy(); d2[1:] = np.inf   # le piege depend de x : pas de translation en x (sx=0 impose)
    idx = np.unravel_index(int(np.argmin(d2)), d2.shape)
    res.append(dict(fx=fx, rot90=k, fy=fy, shift=[int(v) for v in idx], dist_rel=float(np.sqrt(max(d2[idx], 0) / nA)),
                    shift_x_libre=[int(v) for v in idxf], dist_rel_x_libre=float(np.sqrt(max(d2f[idxf], 0) / nA))))
    if best is None or d2[idx] < best[0]: best = (d2[idx], (fx, k, fy), idx, ZB, M[(slice(None), slice(None)) + idx])
d2, op, idx, ZB, Mb = best
U = unitary(Mb)
out = dict(A=a.A, B=a.B, norme_A=float(np.sqrt(nA)), norme_B=float(np.sqrt(nB)))
sans = float(np.sqrt(((np.abs(ZA - ZB0) ** 2).sum()) / nA))
out["dist_rel_sans_symetrie"] = sans
chk = []
for sg in (1, -1):
    Zs = np.roll(ZB, shift=[sg * v for v in idx], axis=(1, 2, 3))
    for Um in (U, U.conj().T):
        Zt = np.einsum("ij,jxyz->ixyz", Um, Zs)
        chk.append((float(np.sqrt((np.abs(ZA - Zt) ** 2).sum() / nA)), sg, Um is U, Zt))
chk.sort(key=lambda t: t[0]); dm, sg, isU, Zt = chk[0]
out["meilleure_op"] = dict(fx=op[0], rot90=op[1], fy=op[2], shift=[int(v) for v in idx], signe_shift=sg, U=[[complex(v).real, complex(v).imag] for v in U.ravel()])
out["dist_rel_formule"] = float(np.sqrt(max(d2, 0) / nA)); out["dist_rel_explicite"] = dm
dif = np.abs(ZA - Zt) ** 2
out["dist_rel_coeur"] = float(np.sqrt(dif[:, core].sum() / (np.abs(ZA - vac)[:, core] ** 2).sum()))
out["sites_coeur"] = int(core.sum()); out["dist_max_site"] = float(np.sqrt(dif.sum(0)).max())
out["rho_min_A"] = float(np.sqrt((np.abs(ZA) ** 2).sum(0)).min()); out["rho_min_B"] = float(np.sqrt((np.abs(ZB0) ** 2).sum(0)).min())
out["toutes_ops_dist_rel"] = sorted(res, key=lambda r: r["dist_rel"])[:6]
out["diagnostic_x_libre_min"] = min(res, key=lambda r: r["dist_rel_x_libre"])
json.dump(out, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "toutes_ops_dist_rel"}, indent=1))
print("six meilleures operations :", [(r["fx"], r["rot90"], r["fy"], r["shift"], round(r["dist_rel"], 5)) for r in out["toutes_ops_dist_rel"]])

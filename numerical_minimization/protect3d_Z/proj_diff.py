"""part276 : apres alignement optimal (comme compare_champs.py : U(2) global, translations y,z, 16 ops discretes, x impose a 0), projette la difference D = A - U g B(.-s) sur les modes de symetrie/mous de A : L_x A (rotation continue autour de x, (y d_z - z d_y)A), d_y A, d_z A, 4 generateurs U(2). Donne les coefficients t = <D,v>/<v,v> (t(L_x) = angle en radian si D ~ t L_x A), cosinus et fraction de ||D||^2 expliquee (base orthonormalisee).
usage : python proj_diff.py A.npy B.npy --out proj.json [--h 0.5]"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("A"); ap.add_argument("B"); ap.add_argument("--out", required=True); ap.add_argument("--h", type=float, default=0.5)
a = ap.parse_args()
A = np.load(a.A).astype(np.float64); B0 = np.load(a.B).astype(np.float64); N = A.shape[1]
cplx = lambda P: np.stack([P[0] + 1j * P[1], P[2] + 1j * P[3]])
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
            if best is None or d2[idx] < best[0]: best = (d2[idx], (fx, k, fy), idx, ZB, M[(slice(None), slice(None)) + idx])
d2, op, idx, ZB, Mb = best
u, s, vh = np.linalg.svd(Mb); U = u @ vh
cands = []
for sg in (1, -1):
    Zs = np.roll(ZB, shift=[sg * v for v in idx], axis=(1, 2, 3))
    for Um in (U, U.conj().T):
        Zt = np.einsum("ij,jxyz->ixyz", Um, Zs); cands.append((float(np.sqrt((np.abs(ZA - Zt) ** 2).sum() / nA)), Zt))
cands.sort(key=lambda t: t[0]); dist, Zt = cands[0]
D = real = None
real = lambda Z: np.stack([Z[0].real, Z[0].imag, Z[1].real, Z[1].imag])
P = A; D = P - real(Zt); nD = float(np.linalg.norm(D))
kf = 2 * np.pi * np.fft.fftfreq(N, d=a.h)
der = lambda ax: np.stack([np.real(np.fft.ifft(1j * kf.reshape([N if i == ax else 1 for i in range(3)]) * np.fft.fft(P[c], axis=ax), axis=ax)) for c in range(4)])
dyP, dzP = der(1), der(2)
xc = (np.arange(N) - N / 2 + 0.5) * a.h
LxP = xc.reshape(1, N, 1) * dzP - xc.reshape(1, 1, N) * dyP
p4 = P.reshape(4, -1)
gU = [np.stack([-p4[1], p4[0], -p4[3], p4[2]]), np.stack([p4[2], p4[3], -p4[0], -p4[1]]), np.stack([-p4[1], p4[0], p4[3], -p4[2]]), np.stack([-p4[3], p4[2], -p4[1], p4[0]])]
vecs = {"Lx": LxP, "dy": dyP, "dz": dzP, "U2_0": gU[0].reshape(P.shape), "U2_1": gU[1].reshape(P.shape), "U2_2": gU[2].reshape(P.shape), "U2_3": gU[3].reshape(P.shape)}
out = dict(A=a.A, B=a.B, op=dict(fx=op[0], rot90=op[1], fy=op[2], shift=[int(v) for v in idx]), dist_rel=dist, norme_D=nD, norme_A=float(np.sqrt(nA)))
Dv = D.ravel(); coefs = {}
for k_, v in vecs.items():
    vv = v.ravel(); nv = float(np.linalg.norm(vv))
    coefs[k_] = dict(norme=nv, t=float(Dv @ vv / (vv @ vv)), cos=float(Dv @ vv / (nD * nv)))
out["projections_individuelles"] = coefs
Q, _ = np.linalg.qr(np.stack([v.ravel() for v in vecs.values()], axis=1))
out["frac_D2_dans_span_7"] = float(((Q.T @ Dv) ** 2).sum() / (Dv @ Dv))
Q1, _ = np.linalg.qr(LxP.ravel().reshape(-1, 1)); out["frac_D2_dans_Lx"] = float((Q1[:, 0] @ Dv) ** 2 / (Dv @ Dv))
cl = (np.abs(ZA - np.array([1, 0])[:, None, None, None]) ** 2).sum(0) > 0.01
out["frac_D2_coeur"] = float((D[:, cl] ** 2).sum() / (Dv @ Dv))
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))

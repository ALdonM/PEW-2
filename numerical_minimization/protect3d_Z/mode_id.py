"""part278 : identifie un vecteur propre (colonne c de vec.npy, boite entiere, ordre (4,N,N,N) aplati) par ses recouvrements avec les generateurs de symetrie
du champ P : Lx P (rotation autour de x, centre = centre de boite), dy P, dz P, 4 generateurs U(2). Donne cos individuels, fraction dans leur span (QR), localisation.
usage : python mode_id.py champ.npy vec.npy --cols 0,1 [--vec2 vec_autre.npy --col2 0] --out f.json"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("vec"); ap.add_argument("--cols", default="0"); ap.add_argument("--vec2", default=""); ap.add_argument("--col2", type=int, default=0)
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--out", required=True)
a = ap.parse_args()
P = np.load(a.champ).astype(np.float64); N = P.shape[1]
kf = 2 * np.pi * np.fft.fftfreq(N, d=a.h)
der = lambda ax: np.stack([np.real(np.fft.ifft(1j * kf.reshape([N if i == ax else 1 for i in range(3)]) * np.fft.fft(P[c], axis=ax), axis=ax)) for c in range(4)])
dyP, dzP = der(1), der(2)
xc = (np.arange(N) - N / 2 + 0.5) * a.h
LxP = xc.reshape(1, N, 1) * dzP - xc.reshape(1, 1, N) * dyP
p4 = P.reshape(4, -1)
gU = [np.stack([-p4[1], p4[0], -p4[3], p4[2]]), np.stack([p4[2], p4[3], -p4[0], -p4[1]]), np.stack([-p4[1], p4[0], p4[3], -p4[2]]), np.stack([-p4[3], p4[2], -p4[1], p4[0]])]
G = {"Lx": LxP, "dy": dyP, "dz": dzP, **{f"U2_{i}": gU[i].reshape(P.shape) for i in range(4)}}
Gm = np.stack([g.ravel() / np.linalg.norm(g.ravel()) for g in G.values()], axis=1)
Q, _ = np.linalg.qr(Gm)
V = np.load(a.vec, mmap_mode="r"); out = dict(champ=a.champ, vec=a.vec, modes=[])
rr = np.sqrt(xc.reshape(N, 1, 1) ** 2 + xc.reshape(1, N, 1) ** 2 + xc.reshape(1, 1, N) ** 2)
for c in (int(s) for s in a.cols.split(",")):
    v = np.array(V[:, c], dtype=np.float64); v /= np.linalg.norm(v)
    cos = {k: float(v @ Gm[:, i]) for i, k in enumerate(G)}
    proj = Q.T @ v
    v4 = (v.reshape(4, N, N, N) ** 2).sum(0)
    # recouvrement avec Lx apres retrait des 6 autres generateurs (Lx pur)
    Gm6 = np.delete(Gm, 0, axis=1); Q6, _ = np.linalg.qr(Gm6); lx = Gm[:, 0] - Q6 @ (Q6.T @ Gm[:, 0]); lx /= np.linalg.norm(lx)
    m = dict(col=c, cos=cos, frac_span7=float((proj ** 2).sum()), cos_Lx_orthogonalise_aux_6=float(v @ lx),
             frac_norme_r_lt_10=float(v4[rr < 10].sum() / v4.sum()), frac_norme_r_lt_20=float(v4[rr < 20].sum() / v4.sum()))
    if a.vec2:
        w = np.array(np.load(a.vec2, mmap_mode="r")[:, a.col2], dtype=np.float64); w /= np.linalg.norm(w); m["cos_avec_vec2"] = float(v @ w)
    out["modes"].append(m)
json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out, indent=1))

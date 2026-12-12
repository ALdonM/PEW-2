"""part270 : analyse des vecteurs (K colonnes float32, ordre (4, N^3) aplati) sauvegardes par hessien_lobpcg.py --savevec, au champ donne.
Pour chaque vecteur : norme, produit H.v recalcule (differences centrees du gradient exact, eps et eps/10) -> quotient de Rayleigh independant et residu ||Hv - lam v|| ; fractions de ||v||^2 par region (masque 28,12,12), profil en |x| (tranches de 4), centre de masse de |v|^2 ; cosinus avec la direction d = fin - champ (option) et entre vecteurs.
usage : python analyse_vec.py champ.npy vec.npy --trap 12,0.01 [--fin ex.npy] --out an.json"""
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import zlat
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("vec")
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default=""); ap.add_argument("--fin", default="")
ap.add_argument("--eps0", type=float, default=1e-4); ap.add_argument("--out", required=True)
a = ap.parse_args()
jax.config.update("jax_enable_x64", True)
cF = 1.0 / (2 * a.e0 ** 2)
if a.trap:
    x0, kap = (float(v) for v in a.trap.split(","))
    _ed = zlat.energy_density
    def _ed_trap(phi, h, mu, cF_, d2):
        g, f, p = _ed(phi, h, mu, cF_, d2)
        n = phi.shape[1]
        xx = (jnp.arange(n) - n / 2 + 0.5) * h
        return g, f * (1.0 + (kap * (jnp.abs(xx) - x0) ** 2)[:, None, None]), p
    zlat.energy_density = _ed_trap
Ej, gE, parts, qdens = zlat.make(a.h, a.mu, cF, a.d2)
P = np.load(a.champ).astype(np.float64); shape = P.shape; N = shape[1]
V = np.load(a.vec).astype(np.float64)
G = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
def hv(v, f):
    eps = a.eps0 * f / np.linalg.norm(v)
    return (G(P + eps * v) - G(P - eps * v)) / (2 * eps)
x1 = np.abs((np.arange(N) - N / 2 + 0.5) * a.h)
inm = (x1[:, None, None] <= 28) & (x1[None, :, None] <= 12) & (x1[None, None, :] <= 12)
d = None
if a.fin:
    d = np.load(a.fin).astype(np.float64) - P; d /= np.linalg.norm(d)
p4 = P.reshape(4, -1)
gens = [np.stack([-p4[1], p4[0], -p4[3], p4[2]]), np.stack([p4[2], p4[3], -p4[0], -p4[1]]),
        np.stack([-p4[1], p4[0], p4[3], -p4[2]]), np.stack([-p4[3], p4[2], -p4[1], p4[0]])]
kf = 2 * np.pi * np.fft.fftfreq(N, d=a.h)
for ax in (1, 2):
    shp = [1, 1, 1]; shp[ax] = N
    gens.append(np.stack([np.real(np.fft.ifft(1j * kf.reshape(shp) * np.fft.fft(P[c], axis=ax), axis=ax)) for c in range(4)]).reshape(4, -1))
xc = (np.arange(N) - N / 2 + 0.5) * a.h
dxP = np.stack([np.real(np.fft.ifft(1j * kf.reshape(N, 1, 1) * np.fft.fft(P[c], axis=0), axis=0)) for c in range(4)])
dyP = np.stack([np.real(np.fft.ifft(1j * kf.reshape(1, N, 1) * np.fft.fft(P[c], axis=1), axis=1)) for c in range(4)])
dzP = np.stack([np.real(np.fft.ifft(1j * kf.reshape(1, 1, N) * np.fft.fft(P[c], axis=2), axis=2)) for c in range(4)])
LxP = (xc.reshape(1, N, 1) * dzP - xc.reshape(1, 1, N) * dyP)   # y d_z - z d_y
ex = {"dx": dxP, "Lx": LxP}
exn = {k: v.ravel() / np.linalg.norm(v) for k, v in ex.items()}
Ysym, _ = np.linalg.qr(np.stack([g.ravel() for g in gens], axis=1))
out = dict(champ=a.champ, vec=a.vec, vecteurs=[])
vs = []
for j in range(V.shape[1]):
    v = V[:, j].reshape(shape); v /= np.linalg.norm(v); vs.append(v)
    H1 = hv(v, 1.0); H2 = hv(v, 0.1)
    rq = float((v * H1).sum()); rq2 = float((v * H2).sum())
    res = float(np.linalg.norm(H1 - rq * v))
    w = (v ** 2).sum(0)
    prof = [float(w[(x1 >= lo) & (x1 < lo + 4)].sum()) for lo in range(0, 32, 4)]
    cm = [float((w * g).sum() / w.sum()) for g in np.meshgrid(*[np.abs((np.arange(N) - N / 2 + 0.5) * a.h)] * 3, indexing="ij")]
    r = dict(j=j, RQ=rq, RQ_eps10=rq2, residu=res, frac_dans_masque_28_12_12=float(w[inm].sum()),
             profil_x_tranches_de_4=prof, centre_de_masse_abs_xyz=cm,
             cos_avec_d=(float((v * d).sum()) if d is not None else None),
             ipr=float((w ** 2).sum() / w.sum() ** 2),
             proj2_sur_sym_U2_et_transl_yz=float(((Ysym.T @ v.ravel()) ** 2).sum()), proj2_sur_U2=float(((Ysym[:, :4].T @ v.ravel()) ** 2).sum()),
             cos_dx_P=float(exn['dx'] @ v.ravel()), cos_Lx_P=float(exn['Lx'] @ v.ravel()), cos_dxP_Lx_entre_eux=float(exn['dx'] @ exn['Lx']))
    out["vecteurs"].append(r)
    print(json.dumps(r), flush=True)
out["cos_entre_vecteurs"] = [[float((vs[i] * vs[j]).sum()) for j in range(len(vs))] for i in range(len(vs))]
json.dump(out, open(a.out, "w"), indent=1)

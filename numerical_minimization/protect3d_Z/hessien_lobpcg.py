"""part261 : plus petites valeurs propres du Hessien projete par LOBPCG preconditionne (alternative a Lanczos, dont les valeurs de Ritz convergent par le haut et lentement vers un quasi-continuum).
Meme energie, meme masque, meme produit Hessien-vecteur (differences centrees du gradient exact, float64) que hessien.py.
Preconditionneur : (K + s)^-1 avec K le Laplacien discret periodique de la boite (symbole sum_i (2-2cos(k_i h))/h^2, fois 2 h^3 : partie cinetique du Hessien), diagonal en Fourier, applique composante par composante, restreint au masque ; s = --shift (echelle des modes mous visee).
Blocs de depart : vecteurs lisses aleatoires, plus (option --dir fichier.npy champ_fin) la direction de descente (fin - champ).
Critere : residu ||H x - lambda x|| / ||x|| par vecteur, ecrit a chaque iteration. LOBPCG minimise le quotient de Rayleigh : les valeurs sont des bornes superieures des valeurs propres, mais leur residu est affiche et la convergence est beaucoup plus rapide que Lanczos nu.
usage : python hessien_lobpcg.py champ.npy --trap 12,0.01 --k 6 --maxit 200 --tmax 17000 --out lob.json [--dir fin.npy]"""
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp
import zlat
from scipy.sparse.linalg import LinearOperator, lobpcg
from scipy.ndimage import gaussian_filter

ap = argparse.ArgumentParser()
ap.add_argument("champ")
ap.add_argument("--h", type=float, default=0.5)
ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25)
ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default="")
ap.add_argument("--xmax", type=float, default=28.0)
ap.add_argument("--ymax", type=float, default=12.0)
ap.add_argument("--zmax", type=float, default=12.0)
ap.add_argument("--k", type=int, default=6)
ap.add_argument("--maxit", type=int, default=60)
ap.add_argument("--tmax", type=float, default=17000.0)
ap.add_argument("--shift", type=float, default=0.05)
ap.add_argument("--eps0", type=float, default=1e-4)
ap.add_argument("--noprec", action="store_true")
ap.add_argument("--dir", default="")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--savevec", default="")
ap.add_argument("--x0", default="", help="fichier .npy (dim, K) float32 : vecteurs de depart (colonnes --x0cols)")
ap.add_argument("--x0cols", default="")
ap.add_argument("--yvec", default="", help="fichier .npy (dim, K) : vecteurs a deflater (colonnes --ycols), ajoutes aux contraintes Y")
ap.add_argument("--ycols", default="")
ap.add_argument("--transY", action="store_true", help="avec --symY : ajoute les translations en y et z (derivee spectrale de P)")
ap.add_argument("--symY", action="store_true", help="contraintes : 4 modes de symetrie globale U(2) sur (Z1,Z2) (Y de lobpcg)")
ap.add_argument("--out", required=True)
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
        U = kap * (jnp.abs(xx) - x0) ** 2
        return g, f * (1.0 + U[:, None, None]), p
    zlat.energy_density = _ed_trap
Ej, gE, parts, qdens = zlat.make(a.h, a.mu, cF, a.d2)
P = np.load(a.champ).astype(np.float64)
shape = P.shape
N = shape[1]
x1 = (np.arange(N) - N / 2 + 0.5) * a.h
M = (np.abs(x1)[:, None, None] <= a.xmax) & (np.abs(x1)[None, :, None] <= a.ymax) & (np.abs(x1)[None, None, :] <= a.zmax)
dim = 4 * int(M.sum())
print("masque : %d sites, dimension %d, N=%d" % (int(M.sum()), dim, N), flush=True)
t0 = time.time()
nh = [0]
G = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)


def hvp(v):
    nh[0] += 1
    eps = a.eps0 / np.linalg.norm(v)
    w = np.zeros(shape); w[:, M] = v.reshape(4, -1)
    return ((G(P + eps * w) - G(P - eps * w)) / (2 * eps))[:, M].ravel()


kk = 2 * np.pi * np.fft.fftfreq(N, d=a.h)
lap = sum(((2 - 2 * np.cos(kk * a.h)) / a.h ** 2)[sh] for sh in ((slice(None), None, None), (None, slice(None), None), (None, None, slice(None))))
sym = 2 * a.h ** 3 * lap + a.shift
Tinv = 1.0 / sym


def prec(v):
    w = np.zeros(shape); w[:, M] = v.reshape(4, -1)
    out = np.stack([np.real(np.fft.ifftn(np.fft.fftn(w[i]) * Tinv)) for i in range(4)])
    return out[:, M].ravel()


class Stop(Exception):
    pass


def mm(V):   # V (dim, k) -> (dim, k) ; suivi en direct, arret propre a --tmax
    if time.time() - t0 > a.tmax:
        raise Stop()
    out = np.stack([hvp(V[:, i]) for i in range(V.shape[1])], axis=1)
    print("  matmat %d colonnes, hvp cumules %d, t=%.0fs" % (V.shape[1], nh[0], time.time() - t0), flush=True)
    return out


def pm(V):
    return np.stack([prec(V[:, i]) for i in range(V.shape[1])], axis=1)


rng = np.random.default_rng(a.seed)
X = []
if a.dir:
    d = (np.load(a.dir).astype(np.float64) - P)[:, M].ravel(); X.append(d / np.linalg.norm(d))
if a.x0:
    V0 = np.load(a.x0, mmap_mode="r")
    for c in a.x0cols.split(","):
        v = np.array(V0[:, int(c)], dtype=np.float64); X.append(v / np.linalg.norm(v))
while len(X) < a.k:
    w = np.stack([gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap") for _ in range(4)])[:, M].ravel()
    X.append(w / np.linalg.norm(w))
X = np.stack(X, axis=1)
Y = None
if a.symY:
    p4 = P[:, M]   # (4, nsites)
    gens = [np.stack([-p4[1], p4[0], -p4[3], p4[2]]),        # phase globale i(Z1,Z2)
            np.stack([p4[2], p4[3], -p4[0], -p4[1]]),        # (Z2,-Z1)
            np.stack([-p4[1], p4[0], p4[3], -p4[2]]),        # i diag(1,-1)
            np.stack([-p4[3], p4[2], -p4[1], p4[0]])]        # i sigma_x
    if a.transY:
        kf = 2 * np.pi * np.fft.fftfreq(N, d=a.h)
        for ax in (1, 2):   # axes spatiaux y, z (P[c] a pour axes x, y, z)
            shp = [1, 1, 1]; shp[ax] = N
            dP = np.stack([np.real(np.fft.ifft(1j * kf.reshape(shp) * np.fft.fft(P[c], axis=ax), axis=ax)) for c in range(4)])
            gens.append(dP[:, M])
    Y = np.stack([g.reshape(4, -1).ravel() if g.ndim == 2 else g.ravel() for g in gens], axis=1)
    del gens
if a.yvec:
    V1 = np.load(a.yvec, mmap_mode="r")
    Yv = np.stack([np.array(V1[:, int(c)], dtype=np.float64) for c in a.ycols.split(",")], axis=1)
    Y = Yv if Y is None else np.concatenate([Y, Yv], axis=1)
if Y is not None:
    Y, _ = np.linalg.qr(Y)
    for j in range(Y.shape[1]):
        hy = hvp(Y[:, j])
        print("contrainte %d : ||H y|| = %.3e , y.Hy = %.3e" % (j, np.linalg.norm(hy), float(Y[:, j] @ hy)), flush=True)
res = dict(champ=a.champ, dim=dim, k=a.k, shift=a.shift, dir=a.dir, iterations=[])
# UN SEUL appel lobpcg (l'audit a montre que des paquets de 10 iterations peuvent rendre le point de depart a chaque fois : scipy renvoie l'iteree de plus petit residu moyen).
# Le budget de temps est donc fixe par --maxit (~6 produits H.v par iteration, ~13 s chacun a N=128).
import warnings
warnings.simplefilter("always")   # part290 : les avertissements scipy (Cholesky, redemarrages) sont ecrits dans le journal
Aop = LinearOperator((dim, dim), matvec=lambda v: hvp(v), matmat=mm, dtype=np.float64)
Mop = None if a.noprec else LinearOperator((dim, dim), matvec=prec, matmat=pm, dtype=np.float64)
try:
    lam, Xc, lh, rh = lobpcg(Aop, X, Y=Y, M=Mop, largest=False, maxiter=a.maxit, tol=1e-30, retLambdaHistory=True, retResidualNormsHistory=True)
except Stop:
    res["arret_tmax"] = True; res["hvp"] = nh[0]; res["t"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    print("ARRET a tmax sans resultat de valeurs propres (hvp %d)" % nh[0], flush=True)
    raise SystemExit(0)
order = np.argsort(lam)
if Y is not None:   # part290 : orthogonalite a Y des vecteurs finaux
    res["max_YtX"] = float(np.abs(Y.T @ Xc).max()); print("max |Y^T x| = %.3e" % res["max_YtX"], flush=True)
for j in order:   # part290 : controle eps/3 de x^T H x pour toute valeur < 1e-3
    if lam[j] < 1e-3:
        xj = Xc[:, j] / np.linalg.norm(Xc[:, j]); e1 = a.eps0
        a.eps0 = e1 / 3.0; hx3 = hvp(xj); a.eps0 = e1
        res.setdefault("controle_eps3", []).append(dict(lam=float(lam[j]), rq_eps3=float(xj @ hx3)))
        print("controle eps/3 : lambda=%.6e  x^T H x (eps/3)=%.6e" % (lam[j], float(xj @ hx3)), flush=True)
if a.savevec:
    np.save(a.savevec, Xc[:, order].astype(np.float32))
for it in range(len(lh)):
    l = np.sort(np.array(lh[it])); r = np.array(rh[it])
    res["iterations"].append(dict(it=it, lam=[float(x) for x in l], residu=[float(x) for x in r]))
    if it % 10 == 0 or it == len(lh) - 1:
        print("it %d  lambda : %s  residu moyen %.2e" % (it, " ".join("%.5f" % x for x in l), float(np.mean(r))), flush=True)
res["lambda_finaux"] = [float(lam[i]) for i in order]
res["hvp"] = nh[0]; res["t"] = time.time() - t0
json.dump(res, open(a.out, "w"), indent=1)
print("fin : %d produits Hessien-vecteur, t=%.0fs, lambda finaux : %s" % (nh[0], time.time() - t0, res["lambda_finaux"]), flush=True)

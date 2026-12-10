"""part255 : plus petites valeurs propres du Hessien de l'energie (celle de halo_relax_pen2 : modele Z, nu=0, piege harmonique sur f) en un champ relaxe.
Produit Hessien-vecteur par differences centrees du gradient exact (jax, float64) : Hv = (g(x+eps v) - g(x-eps v)) / (2 eps), eps = eps0 / ||v||.
Sous-espace : sites du masque |x|<=xmax, |y|<=ymax, |z|<=zmax (le reste du champ est fige a sa valeur) : le Hessien est donc PROJETE sur ce masque
(ses valeurs propres sont >= celles du Hessien complet : une instabilite hors masque ne serait pas vue). Norme euclidienne des tableaux (le facteur h^3 de l'energie est inclus).
Lanczos a reorthogonalisation complete ; valeurs de Ritz et estimations de residu |beta_m s_m,i| ecrites tous les --chk pas. Controles integres : symetrie <u,Hv>-<v,Hu>, sensibilite a eps.
usage : python hessien.py champ.npy --h 0.5 --trap 12,0.01 --out hess.json [--xmax 28 --ymax 12 --zmax 12 --m 400 --tmax 16000 --nev 12]"""
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp
import zlat
from scipy.linalg import eigh_tridiagonal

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
ap.add_argument("--m", type=int, default=400, help="nombre max de pas de Lanczos")
ap.add_argument("--tmax", type=float, default=16000.0)
ap.add_argument("--nev", type=int, default=12)
ap.add_argument("--chk", type=int, default=25)
ap.add_argument("--eps0", type=float, default=1e-4)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--v0", default="", help="fichier .npy : vecteur de depart de Lanczos = (fichier - champ) restreint au masque (norme conservee affichee)")
ap.add_argument("--qdtype", default="float64", choices=["float64", "float32"], help="stockage de la base de Lanczos (float32 : moitie de memoire, reorthogonalisation a 1e-7)")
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


def grad(p):
    return np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)


def hvp(v, eps0=None):
    nh[0] += 1
    eps = (eps0 or a.eps0) / np.linalg.norm(v)
    w = np.zeros(shape); w[:, M] = v.reshape(4, -1)
    return ((grad(P + eps * w) - grad(P - eps * w)) / (2 * eps))[:, M].ravel()


g0 = grad(P)
print("|g| complet %.3e, |g| sur le masque %.3e, |g| hors masque %.3e" % (np.sqrt(np.mean(g0 ** 2)), np.sqrt(np.mean(g0[:, M] ** 2)), np.sqrt(np.mean(g0[:, ~M] ** 2))), flush=True)
rng = np.random.default_rng(a.seed)
# controles du Hessien-vecteur (vecteurs aleatoires lisses localises)
from scipy.ndimage import gaussian_filter


def vect():
    w = np.stack([gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap") for _ in range(4)])
    return w[:, M].ravel()


u, v = vect(), vect()
Hv, Hu = hvp(v), hvp(u)
sym = abs(u @ Hv - v @ Hu) / (abs(u @ Hv) + abs(v @ Hu) + 1e-300)
Hv2 = hvp(v, a.eps0 * 0.1)
sens = np.linalg.norm(Hv - Hv2) / np.linalg.norm(Hv)
print("controle symetrie |<u,Hv>-<v,Hu>|/somme = %.2e ; sensibilite eps (1e-4 vs 1e-5) = %.2e ; t=%.0fs" % (sym, sens, time.time() - t0), flush=True)
res = dict(champ=a.champ, dim=dim, g_masque=float(np.sqrt(np.mean(g0[:, M] ** 2))), g_hors=float(np.sqrt(np.mean(g0[:, ~M] ** 2))), sym=float(sym), sens=float(sens), trap=a.trap, etapes=[])
# Lanczos
if a.v0:
    dfull = np.load(a.v0).astype(np.float64) - P
    q = dfull[:, M].ravel()
    print("v0 : fraction de la norme de d dans le masque = %.4f ; ||d||=%.4g" % (np.linalg.norm(q) / np.linalg.norm(dfull), np.linalg.norm(dfull)), flush=True)
    res["v0"] = a.v0; res["v0_fraction_masque"] = float(np.linalg.norm(q) / np.linalg.norm(dfull))
    q = q / np.linalg.norm(q)
else:
    q = vect(); q /= np.linalg.norm(q)
Q = np.zeros((a.m + 1, dim), dtype=np.dtype(a.qdtype)); Q[0] = q
al, be = [], []
for j in range(a.m):
    w = hvp(Q[j].astype(np.float64))
    aj = float(Q[j].astype(np.float64) @ w); al.append(aj)
    w -= aj * Q[j]
    if j > 0: w -= be[-1] * Q[j - 1].astype(np.float64)
    for _ in range(2):   # reorthogonalisation complete (deux passes)
        if Q.dtype == np.float64:
            w -= Q[:j + 1].T @ (Q[:j + 1] @ w)
        else:   # base en float32 : produits en float32 (pas de copie float64 de la base), correction ajoutee en float64
            c = Q[:j + 1] @ w.astype(np.float32)
            w -= (c @ Q[:j + 1]).astype(np.float64)
    b = float(np.linalg.norm(w)); be.append(b)
    if b < 1e-12: print('Lanczos : sous-espace invariant atteint', flush=True); a.m = j + 1
    Q[j + 1] = w / max(b, 1e-300)
    stop = (time.time() - t0 > a.tmax) or j >= a.m - 1
    if (j + 1) % a.chk == 0 or stop:
        th, S = eigh_tridiagonal(np.array(al), np.array(be[:-1]))
        r = np.abs(b * S[-1, :])
        k = min(a.nev, len(th))
        res["etapes"].append(dict(pas=j + 1, hvp=nh[0], t=time.time() - t0, ritz=[float(x) for x in th[:k]], residu=[float(x) for x in r[:k]]))
        print("pas %d  t=%.0fs  Ritz bas : %s" % (j + 1, time.time() - t0, " ".join("%.4f(%.0e)" % (x, y) for x, y in zip(th[:k], r[:k]))), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    if stop: break
print("fin : %d produits Hessien-vecteur, t=%.0fs" % (nh[0], time.time() - t0), flush=True)

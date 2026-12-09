"""part259 : courbure du Hessien (quotient de Rayleigh) et profil d'energie le long de la direction d = fin - depart, au point de depart (col suppose).
Rigoureux : pour tout vecteur d, lambda_min(H) <= d.H.d / d.d. Un quotient NEGATIF demontre une direction de courbure negative (le point n'est pas un minimum local).
Energie : celle de halo_relax_pen2 (modele Z, nu=0, piege harmonique sur f). H d par differences centrees du gradient exact (float64), eps = eps0/||d||.
Profil : E_tot(t) = E(depart + t d), t dans --ts. Les champs sont non contraints (4 composantes, pas de projection) : le profil est un trait droit dans l'espace des champs.
usage : python rq_descente.py depart.npy fin1.npy fin2.npy ... --trap 12,0.01 --out rq.json"""
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp
import zlat

ap = argparse.ArgumentParser()
ap.add_argument("depart")
ap.add_argument("fins", nargs="+")
ap.add_argument("--h", type=float, default=0.5)
ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25)
ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default="")
ap.add_argument("--eps0", type=float, default=1e-4)
ap.add_argument("--ts", default="0,0.005,0.01,0.02,0.05,0.1,0.2,0.3,0.5,0.7,1.0")
ap.add_argument("--dref", default="", help="si donne : d = fin - dref (au lieu de fin - depart) ; le Hessien et le profil restent ceux de depart (ex. depart = col raffine, dref = col non raffine ou part la relaxation)")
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
P0 = np.load(a.depart).astype(np.float64)
ts = [float(t) for t in a.ts.split(",")]
E = lambda p: float(Ej(jnp.array(p, dtype=jnp.float64)))
G = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
t0 = time.time()
E0 = E(P0)
res = dict(depart=a.depart, E0=E0, g_rms=float(np.sqrt(np.mean(G(P0) ** 2))), cas=[])
print("depart %s : E=%.6f |g|rms=%.2e" % (a.depart, E0, res["g_rms"]), flush=True)
for f in a.fins:
    P1 = np.load(f).astype(np.float64)
    d = P1 - (np.load(a.dref).astype(np.float64) if a.dref else P0)
    nd = np.linalg.norm(d)
    eps = a.eps0 / nd
    Hd = (G(P0 + eps * d) - G(P0 - eps * d)) / (2 * eps)
    rq = float(np.sum(d * Hd) / np.sum(d * d))
    # controle : meme quotient avec eps/10
    eps2 = eps * 0.1
    Hd2 = (G(P0 + eps2 * d) - G(P0 - eps2 * d)) / (2 * eps2)
    rq2 = float(np.sum(d * Hd2) / np.sum(d * d))
    gd = float(np.sum(G(P0) * d) / nd)     # pente d'energie le long de d (unitaire)
    prof = [(t, E(P0 + t * d) - E0) for t in ts]
    res["cas"].append(dict(fin=f, norme_d=float(nd), rq=rq, rq_eps_div10=rq2, pente=gd, profil=prof, E_fin=E(P1)))
    print("fin %s : ||d||=%.4g  RQ=%.6g (eps/10 : %.6g)  pente=%.3g  E_fin-E0=%.4f" % (f, nd, rq, rq2, gd, E(P1) - E0), flush=True)
    print("   profil dE(t) : " + " ".join("%.3g:%.4g" % (t, e) for t, e in prof), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
print("fin t=%.0fs" % (time.time() - t0), flush=True)

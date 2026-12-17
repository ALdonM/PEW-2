"""part284 : au champ P, g.u, u.H.u (Hv par differences centrees du gradient exact, eps=1e-4, controle eps/10) et pas suggere t = fac * (-g.u) / (u.H.u) le long de u (colonne c de vec.npy, norme L2 = 1). Ecrit t dans un fichier texte.
usage : python uHu.py champ.npy vec.npy col out.txt --trap 12,0.01 --fac 0.7"""
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import zlat
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("vec"); ap.add_argument("col", type=int); ap.add_argument("out")
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default=""); ap.add_argument("--fac", type=float, default=0.7)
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
P = np.array(np.load(a.champ), dtype=np.float64); shape = P.shape
Gf = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
u = np.array(np.load(a.vec, mmap_mode="r")[:, a.col], dtype=np.float64).reshape(shape); u /= np.linalg.norm(u)
g = Gf(P); gu = float((g * u).sum())
cs = []
for eps in (1e-4, 1e-5):
    cs.append(float((u * (Gf(P + eps * u) - Gf(P - eps * u))).sum() / (2 * eps)))
c = cs[0]
t = a.fac * (-gu) / c if c > 0 else 0.0
print("g.u = %.4e  u.H.u = %.4e (eps 1e-4) %.4e (eps 1e-5)  |g|rms = %.4e  t suggere = %.4f (fac %.2f)" % (gu, cs[0], cs[1], float(np.sqrt(np.mean(g ** 2))), t, a.fac), flush=True)
open(a.out, "w").write("%.8f\n" % t)
json.dump(dict(gu=gu, uHu=cs, g_rms=float(np.sqrt(np.mean(g ** 2))), t=t), open(a.out + ".json", "w"))

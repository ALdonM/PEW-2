"""part271 : profil d'energie E(P + t v) le long de directions (vecteurs propres approches du col, direction de sortie d, sa projection sur leur sous-espace).
E = energie des scripts (meme piege). usage : python profil_vec.py champ.npy vec.npy --trap 12,0.01 --fin ex.npy --ts -1.5,1.5,31 --out prof.json"""
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import zlat
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("vec"); ap.add_argument("--fin", default="")
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default=""); ap.add_argument("--ts", default="-1.5,1.5,31"); ap.add_argument("--out", required=True)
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
P = np.load(a.champ).astype(np.float64); shape = P.shape
V = np.load(a.vec).astype(np.float64)
dirs = {f"v{j}": V[:, j].reshape(shape) / np.linalg.norm(V[:, j]) for j in range(V.shape[1])}
if a.fin:
    d = np.load(a.fin).astype(np.float64) - P
    cs = [float((d * dirs[f"v{j}"]).sum()) for j in range(V.shape[1])]
    dp = sum(c * dirs[f"v{j}"] for j, c in enumerate(cs))
    dirs["d_norm"] = d / np.linalg.norm(d)
    dirs["d_proj_vecteurs"] = dp / np.linalg.norm(dp)
    print("composantes de d sur v_j :", cs, "||d||", float(np.linalg.norm(d)), flush=True)
lo, hi, n = a.ts.split(","); ts = np.linspace(float(lo), float(hi), int(n))
E0 = float(Ej(jnp.array(P)))
out = dict(champ=a.champ, E0=E0, ts=[float(t) for t in ts], profils={})
for k, u in dirs.items():
    es = [float(Ej(jnp.array(P + t * u))) - E0 for t in ts]
    out["profils"][k] = es
    i = int(np.argmin(es))
    print(k, "min dE = %.5f en t = %.3f ; dE(+/-0.5) = %.5f %.5f" % (es[i], ts[i], es[int(np.argmin(abs(ts + 0.5)))], es[int(np.argmin(abs(ts - 0.5)))]), flush=True)
json.dump(out, open(a.out, "w"), indent=1)

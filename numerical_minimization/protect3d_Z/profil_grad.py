"""part282 : profil 1D de E, de la derivee directionnelle g.u et de |g|rms le long de directions u (norme L2 = 1) au champ P : E(P+t u), g(P+t u).u, |g(P+t u)|rms.
Directions : colonnes choisies de fichiers (--dir fichier.npy:col), plus -g/|g| (steepest descent, 'mg').
Analyse : c(t) = (g.u(+t) - g.u(-t)) / (2t) (courbure effective), b(t) = (g.u(+t) + g.u(-t) - 2 g.u(0)) / t^2 (terme quadratique de g.u = 2x cubique).
usage : python profil_grad.py champ.npy --trap 12,0.01 --dir vec_atc.npy:0 --dir vec_a1.npy:0 --ts 0.01,0.03,0.1,0.3,1,3,10,30 --out prof.json"""
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import zlat
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("--dir", action="append", default=[])
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default=""); ap.add_argument("--ts", default="0.01,0.03,0.1,0.3,1,3,10,30"); ap.add_argument("--out", required=True)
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
Gf = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
Ef = lambda p: float(Ej(jnp.array(p, dtype=jnp.float64)))
rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
g0 = Gf(P); E0 = Ef(P)
print("depart : E0=%.9f |g|rms=%.4e" % (E0, rms(g0)), flush=True)
dirs = {}
for s in a.dir:
    f, c = s.split(":")
    v = np.array(np.load(f, mmap_mode="r")[:, int(c)], dtype=np.float64).reshape(shape)
    dirs["%s[%s]" % (f, c)] = v / np.linalg.norm(v)
dirs["mg"] = -g0 / np.linalg.norm(g0)
ts = [float(t) for t in a.ts.split(",")]
out = dict(champ=a.champ, E0=E0, g0_rms=rms(g0), ts=ts, profils={})
for k, u in dirs.items():
    gu0 = float((g0 * u).sum())
    rows = {}
    for t in [-x for x in reversed(ts)] + [0.0] + ts:
        if t == 0.0:
            rows[t] = dict(dE=0.0, gu=gu0, grms=rms(g0)); continue
        Pt = P + t * u; gt = Gf(Pt)
        rows[t] = dict(dE=Ef(Pt) - E0, gu=float((gt * u).sum()), grms=rms(gt))
    an = []
    for t in ts:
        c = (rows[t]["gu"] - rows[-t]["gu"]) / (2 * t)
        b = (rows[t]["gu"] + rows[-t]["gu"] - 2 * gu0) / t ** 2
        an.append(dict(t=t, c_eff=c, b_quad=b, dE_sym=0.5 * (rows[t]["dE"] + rows[-t]["dE"])))
        print(k, "t=%g  c_eff=%.4e  b=%.4e  dE(+)=%.4e dE(-)=%.4e  |g|(+)=%.3e |g|(-)=%.3e" % (t, c, b, rows[t]["dE"], rows[-t]["dE"], rows[t]["grms"], rows[-t]["grms"]), flush=True)
    out["profils"][k] = dict(gu0=gu0, lignes={("%g" % t): r for t, r in rows.items()}, analyse=an)
    json.dump(out, open(a.out, "w"), indent=1)
json.dump(out, open(a.out, "w"), indent=1)

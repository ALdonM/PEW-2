"""part283 : diagnostic du gradient au champ P : dtype du fichier ; spectre radial de g (fraction de ||g||^2 par tranche de |k|) ; repartition spatiale en x ; projection sur vec0 ; test d'arrondi float32 (g de P arrondi en float32 puis relu en float64, et ecart au g de P).
usage : python diag_g.py champ.npy --trap 12,0.01 --vec vec_atc.npy:0 --out diag.json"""
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import zlat
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("--vec", default="")
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default=""); ap.add_argument("--out", required=True)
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
raw = np.load(a.champ, mmap_mode="r"); dtype = str(raw.dtype)
P = np.array(raw, dtype=np.float64); shape = P.shape; N = shape[1]
Gf = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
g = Gf(P); n2 = float((g ** 2).sum())
out = dict(champ=a.champ, dtype_fichier=dtype, g_rms=rms(g), g_norme2=float(np.sqrt(n2)))
print("dtype du fichier :", dtype, " |g|rms = %.4e" % rms(g), flush=True)
# spectre radial
kk = np.fft.fftfreq(N, d=1.0 / N)
KX, KY, KZ = np.meshgrid(kk, kk, kk, indexing="ij")
kr = np.sqrt(KX ** 2 + KY ** 2 + KZ ** 2) / (N / 2)  # 1 = Nyquist sur un axe
pw = sum(np.abs(np.fft.fftn(g[c])) ** 2 for c in range(4)); pw = pw / pw.sum()
edges = [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.8]
out["spectre_g_fraction"] = {"%.1f-%.1f" % (edges[i], edges[i + 1]): float(pw[(kr >= edges[i]) & (kr < edges[i + 1])].sum()) for i in range(len(edges) - 1)}
print("fraction de |g|^2 par tranche de |k|/k_Nyquist :", out["spectre_g_fraction"], flush=True)
# repartition en x (8 tranches)
gx = (g ** 2).sum(axis=(0, 2, 3)); out["g2_par_tranche_x"] = [float(v) for v in np.add.reduceat(gx, np.arange(0, N, N // 8)) / gx.sum()]
print("fraction de |g|^2 par tranche de x (8) :", out["g2_par_tranche_x"], flush=True)
# projection sur vec0
if a.vec:
    f, c = a.vec.split(":")
    u = np.array(np.load(f, mmap_mode="r")[:, int(c)], dtype=np.float64).reshape(shape); u /= np.linalg.norm(u)
    gu = float((g * u).sum()); out["g_dot_vec0"] = gu; out["cos_g_vec0"] = gu / np.sqrt(n2)
    gp = g - gu * u; out["g_perp_rms"] = rms(gp)
    print("g.vec0 = %.4e cos = %.4f |g_perp|rms = %.3e" % (gu, out["cos_g_vec0"], out["g_perp_rms"]), flush=True)
# test d'arrondi float32
P32 = P.astype(np.float32).astype(np.float64)
g32 = Gf(P32)
out["rondeur_f32"] = dict(delta_P_rms=rms(P32 - P), g32_rms=rms(g32), ecart_g_rms=rms(g32 - g))
print("arrondi float32 : |dP|rms = %.3e  |g(P32)|rms = %.3e  |g(P32)-g(P)|rms = %.3e" % (rms(P32 - P), rms(g32), rms(g32 - g)), flush=True)
json.dump(out, open(a.out, "w"), indent=1)

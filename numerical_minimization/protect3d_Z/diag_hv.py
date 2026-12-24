"""part290 c0 : diagnostic du produit Hessien-vecteur (asymetrie, sensibilite a eps) au champ relax285. usage : python diag_hv.py relax285.npy vec.npy --out diag_hv.json"""
import argparse, json, time
import numpy as np, jax, jax.numpy as jnp
import zlat
from scipy.ndimage import gaussian_filter
ap = argparse.ArgumentParser(); ap.add_argument("champ"); ap.add_argument("vec"); ap.add_argument("--out", required=True)
a = ap.parse_args(); jax.config.update("jax_enable_x64", True)
h, mu, e0, d2, x0, kap = 0.5, 0.375, 0.25, 1e-3, 12.0, 0.01; cF = 1 / (2 * e0 ** 2)
_ed = zlat.energy_density
def _ed_trap(phi, h_, mu_, cF_, d2_):
    g, f, p = _ed(phi, h_, mu_, cF_, d2_); n = phi.shape[1]
    xx = (jnp.arange(n) - n / 2 + 0.5) * h_; U = kap * (jnp.abs(xx) - x0) ** 2
    return g, f * (1.0 + U[:, None, None]), p
zlat.energy_density = _ed_trap
Ej, gE, parts, qdens = zlat.make(h, mu, cF, d2)
P = np.load(a.champ).astype(np.float64); shape = P.shape; N = shape[1]
G = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
def hv(v, eps0):
    eps = eps0 / np.linalg.norm(v); w = v.reshape(shape)
    return ((G(P + eps * w) - G(P - eps * w)) / (2 * eps)).ravel()
V = np.load(a.vec, mmap_mode="r")
x = np.array(V[:, 0], dtype=np.float64); x /= np.linalg.norm(x)
rng = np.random.default_rng(7)
y = np.stack([gaussian_filter(rng.standard_normal((N, N, N)), 2.0, mode="wrap") for _ in range(4)]).ravel(); y /= np.linalg.norm(y)
t0 = time.time(); r = {}
Hx = hv(x, 1e-4); Hx3 = hv(x, 1e-4 / 3); Hy = hv(y, 1e-4)
lam = float(x @ Hx); lam3 = float(x @ Hx3)
r.update(lam_eps=lam, lam_eps3=lam3, res_eps=float(np.linalg.norm(Hx - lam * x)), res_eps3=float(np.linalg.norm(Hx3 - lam3 * x)),
         diff_Hx_eps_eps3=float(np.linalg.norm(Hx - Hx3)), asym_yHx_minus_xHy=float(y @ Hx - x @ Hy), scale_yHx=float(abs(y @ Hx)), g_dot_x=None, t=time.time() - t0)
json.dump(r, open(a.out, "w"), indent=1); print(json.dumps(r, indent=1))

"""part267 : decomposition de la direction de sortie d = fin - champ selon un masque (|x|<=xmax, |y|<=ymax, |z|<=zmax) : d = d_in + d_out.
Calcule H d_in et H d_out au point `champ` (differences centrees du gradient exact float64, eps = eps0/||v||, controle eps/10), puis
RQ(d), RQ(d_in), RQ(d_out) et le terme croise 2 d_in.H.d_out. Repartition de la norme de d par regions (|x|>xmax, |y|>ymax, |z|>zmax).
usage : python rq_masque.py champ.npy fin.npy --trap 12,0.01 --xmax 28 --ymax 12 --zmax 12 --out rqm.json"""
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp
import zlat

ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("fin")
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default="")
ap.add_argument("--masks", default="28,12,12;28,9,9;28,20,20;40,12,12", help="liste xmax,ymax,zmax separes par ;")
ap.add_argument("--eps0", type=float, default=1e-4)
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
d = np.load(a.fin).astype(np.float64) - P
N = P.shape[1]
x1 = np.abs((np.arange(N) - N / 2 + 0.5) * a.h)
G = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)


def Hv(v, e0=a.eps0):
    eps = e0 / np.linalg.norm(v)
    return (G(P + eps * v) - G(P - eps * v)) / (2 * eps)


def dot(u, v): return float(np.sum(u * v))


nd = np.linalg.norm(d)
res = dict(champ=a.champ, fin=a.fin, norme_d=float(nd), regions={}, masques=[])
t0 = time.time()
for nm, m in (("|x|>28", x1[:, None, None] > 28), ("|y|>12", x1[None, :, None] > 12), ("|z|>12", x1[None, None, :] > 12), ("|y|>12 ou |z|>12", (x1[None, :, None] > 12) | (x1[None, None, :] > 12))):
    mm = np.broadcast_to(m, d.shape[1:])
    res["regions"][nm] = float(np.linalg.norm(d[:, mm]) ** 2 / nd ** 2)
print("norme de d %.4g ; fraction de ||d||^2 par region : %s" % (nd, res["regions"]), flush=True)
Hd = Hv(d); Hd2 = Hv(d, a.eps0 * 0.1)
res["RQ_d"] = dot(d, Hd) / nd ** 2; res["RQ_d_eps10"] = dot(d, Hd2) / nd ** 2
print("RQ(d entier) = %.6e (eps/10 : %.6e)  t=%.0fs" % (res["RQ_d"], res["RQ_d_eps10"], time.time() - t0), flush=True)
for spec in a.masks.split(";"):
    xm, ym, zm = (float(v) for v in spec.split(","))
    M = (x1[:, None, None] <= xm) & (x1[None, :, None] <= ym) & (x1[None, None, :] <= zm)
    din = np.where(M[None], d, 0.0); dout = d - din
    ni, no = np.linalg.norm(din), np.linalg.norm(dout)
    r = dict(masque=spec, norme_in=float(ni), norme_out=float(no), frac_norme_in=float(ni / nd))
    if ni > 0:
        Hi = Hv(din); r["RQ_in"] = dot(din, Hi) / ni ** 2
        Hi2 = Hv(din, a.eps0 * 0.1); r["RQ_in_eps10"] = dot(din, Hi2) / ni ** 2
    if no > 0:
        Ho = Hv(dout); r["RQ_out"] = dot(dout, Ho) / no ** 2
        Ho2 = Hv(dout, a.eps0 * 0.1); r["RQ_out_eps10"] = dot(dout, Ho2) / no ** 2
    if ni > 0 and no > 0:
        r["terme_croise_2dinHdout"] = 2 * dot(din, Ho)
        r["verif_RQ_d"] = (dot(din, Hi) + dot(dout, Ho) + 2 * dot(din, Ho)) / nd ** 2
    res["masques"].append(r)
    print(json.dumps(r), " t=%.0fs" % (time.time() - t0), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
json.dump(res, open(a.out, "w"), indent=1)

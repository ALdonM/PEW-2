"""part283 : COPIE de newton_raffine2.py (part281) avec operateur PROJETE P H P pour MINRES, --nback (nombre de reculs) et JSON de E a chaque pas. Avant : part281 = COPIE de newton_raffine.py (part263) avec --proj (projette g et d hors de l'espace des directions de --proj) et --rtol. Raffinement d'un point stationnaire (col ou minimum) par Newton-MINRES sur le gradient : resout H d = -g (H indefini admis, MINRES), met a jour, controle |g|rms.
H d par differences centrees du gradient exact (float64) sur la boite complete (pas de masque), meme energie que halo_relax_pen2 (piege harmonique sur f).
Preconditionneur MINRES : (K + shift)^-1 (SPD, diagonal en Fourier). Recul de pas (jusqu'a 3 demi-pas) si |g|rms n'a pas baisse. Champ sauvegarde a chaque pas accepte.
usage : python newton_raffine.py champ.npy --trap 12,0.01 --nstep 4 --miniter 120 --tmax 9000 --out raff.npy --json raff.json"""
import argparse, json, time
import numpy as np
import jax, jax.numpy as jnp
import zlat
from scipy.sparse.linalg import LinearOperator, minres

ap = argparse.ArgumentParser()
ap.add_argument("champ")
ap.add_argument("--h", type=float, default=0.5)
ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25)
ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default="")
ap.add_argument("--nstep", type=int, default=4)
ap.add_argument("--miniter", type=int, default=120)
ap.add_argument("--shift", type=float, default=0.05)
ap.add_argument("--eps0", type=float, default=1e-4)
ap.add_argument("--tmax", type=float, default=9000.0)
ap.add_argument("--proj", default="")
ap.add_argument("--nback", type=int, default=4)
ap.add_argument("--rtol", type=float, default=1e-6)
ap.add_argument("--out", required=True)
ap.add_argument("--json", required=True)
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
G = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
E = lambda p: float(Ej(jnp.array(p, dtype=jnp.float64)))
kk = 2 * np.pi * np.fft.fftfreq(N, d=a.h)
lap = sum(((2 - 2 * np.cos(kk * a.h)) / a.h ** 2)[sh] for sh in ((slice(None), None, None), (None, slice(None), None), (None, None, slice(None))))
Tinv = 1.0 / (2 * a.h ** 3 * lap + a.shift)
nh = [0]


def hvp(v):
    nh[0] += 1
    eps = a.eps0 / max(np.linalg.norm(v), 1e-300)
    w = v.reshape(shape)
    return ((G(P + eps * w) - G(P - eps * w)) / (2 * eps)).ravel()


def prec(v):
    w = v.reshape(shape)
    return np.stack([np.real(np.fft.ifftn(np.fft.fftn(w[i]) * Tinv)) for i in range(4)]).ravel()


dim = P.size
if a.proj:
    Sq, _ = np.linalg.qr(np.load(a.proj).astype(np.float64))
    pj = lambda v: v - Sq @ (Sq.T @ v)
    print("proj : %d directions de symetrie retirees de g et d" % Sq.shape[1], flush=True)
else:
    pj = lambda v: v
A = LinearOperator((dim, dim), matvec=lambda v: pj(hvp(pj(v))), dtype=np.float64)
M = LinearOperator((dim, dim), matvec=prec, dtype=np.float64)
rms = lambda x: float(np.sqrt(np.mean(x ** 2)))
t0 = time.time()
g = G(P)
log = dict(champ=a.champ, pas=[dict(k=0, g_rms=rms(g), E=E(P), t=0.0, hvp=0)])
print("depart : |g|rms=%.3e E=%.6f" % (rms(g), log["pas"][0]["E"]), flush=True)
for k in range(1, a.nstep + 1):
    if time.time() - t0 > a.tmax:
        break
    d, info = minres(A, -pj(g.ravel()), M=M, maxiter=a.miniter, rtol=a.rtol)
    d = pj(d).reshape(shape)
    res_lin = float(np.linalg.norm(A.matvec(d.ravel()) + pj(g.ravel())) / np.linalg.norm(pj(g.ravel())))
    s = 1.0
    ok = False
    for _ in range(a.nback):
        Pn = P + s * d
        gn = G(Pn)
        if rms(pj(gn.ravel())) < rms(pj(g.ravel())):
            ok = True
            break
        s *= 0.5
    print("pas %d : |d|rms=%.3e  residu lineaire %.2e  s=%.3g  |g|rms %.3e -> %.3e  accepte=%s  hvp=%d t=%.0fs" % (k, rms(d), res_lin, s, rms(g), rms(gn), ok, nh[0], time.time() - t0), flush=True)
    log["pas"].append(dict(k=k, gperp_avant=rms(pj(g.ravel())), gperp_apres=rms(pj(gn.ravel())), d_rms=rms(d), res_lin=res_lin, s=s, g_avant=rms(g), g_apres=rms(gn), accepte=ok, E=E(Pn) if ok else None, hvp=nh[0], t=time.time() - t0))
    json.dump(log, open(a.json, "w"), indent=1)
    if not ok:
        break
    P, g = Pn, gn
    np.save(a.out, P)
log["g_final"] = rms(g); log["E_final"] = E(P)
np.save(a.out, P)
json.dump(log, open(a.json, "w"), indent=1)
print("fin : |g|rms=%.3e E=%.6f" % (log["g_final"], log["E_final"]), flush=True)

"""part272 : certificat de signe par matrice de Gram. V = [colonnes de plusieurs fichiers], orthonormalisee (QR), G = V^T H V (H.V par differences centrees du gradient exact, eps et eps/10). Les valeurs propres de G majorent les k plus basses valeurs propres de H (Cauchy) : n valeurs propres de G < 0  =>  au moins n valeurs propres negatives de H.
usage : python gram_cert.py champ.npy --trap 12,0.01 --sel fichier1.npy:0,1 --sel fichier2.npy:0,1,2 --out gram.json"""
import argparse, json
import numpy as np
import jax, jax.numpy as jnp
import zlat
ap = argparse.ArgumentParser()
ap.add_argument("champ"); ap.add_argument("--sel", action="append", required=True)
ap.add_argument("--h", type=float, default=0.5); ap.add_argument("--mu", type=float, default=0.375)
ap.add_argument("--e0", type=float, default=0.25); ap.add_argument("--d2", type=float, default=1e-3)
ap.add_argument("--trap", default=""); ap.add_argument("--eps0", type=float, default=1e-4); ap.add_argument("--out", required=True)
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
G_ = lambda p: np.array(gE(jnp.array(p, dtype=jnp.float64)), dtype=np.float64)
cols = []; labels = []
for s in a.sel:
    f, cs = s.split(":")
    V = np.load(f, mmap_mode="r")
    for c in cs.split(","):
        cols.append(np.array(V[:, int(c)], dtype=np.float64)); labels.append("%s[%s]" % (f, c))
Vm = np.stack(cols, axis=1)
Q, R = np.linalg.qr(Vm)
print("norme des colonnes avant QR et |R| diag :", [float(np.linalg.norm(c)) for c in cols], [float(abs(R[i, i])) for i in range(R.shape[0])], flush=True)
print("recouvrement avant QR (Gram des colonnes normalisees) :", (Vm / np.linalg.norm(Vm, axis=0)).T @ (Vm / np.linalg.norm(Vm, axis=0)), flush=True)
def hv(v, f):
    eps = a.eps0 * f / np.linalg.norm(v)
    w = v.reshape(shape)
    return ((G_(P + eps * w) - G_(P - eps * w)) / (2 * eps)).ravel()
n = Q.shape[1]
HQ = np.stack([hv(Q[:, j], 1.0) for j in range(n)], axis=1)
HQ2 = np.stack([hv(Q[:, j], 0.1) for j in range(n)], axis=1)
G1 = Q.T @ HQ; G2 = Q.T @ HQ2
out = dict(champ=a.champ, labels=labels, n=n)
for nom, G in (("eps", G1), ("eps10", G2)):
    asym = float(np.abs(G - G.T).max())
    Gs = 0.5 * (G + G.T)
    w = np.linalg.eigvalsh(Gs)
    out[nom] = dict(G=Gs.tolist(), asymetrie_max=asym, valeurs_propres=[float(x) for x in w], nb_negatives=int((w < 0).sum()), diag=[float(Gs[i, i]) for i in range(n)])
    print(nom, "asymetrie max %.2e" % asym, "valeurs propres de G :", w, "nb negatives", int((w < 0).sum()), flush=True)
    print(nom, "diagonale :", np.diag(Gs), flush=True)
json.dump(out, open(a.out, "w"), indent=1)

"""part236 : profil sphérique delta(r)=<1-rho> autour d'un noeud relaxé (rho=sqrt(sum phi^2), vide=1), quadrupôle, ajustements en loi de puissance,
force newtonienne prédite c_F*|d delta/dr|, estimation des images périodiques. usage : python3 -I profil_rho236.py CHAMP.npy COMP.json CF OUT.json"""
import sys, json, numpy as np
fn, cj, cF, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
phi = np.load(fn).astype(np.float64); N = phi.shape[-1]; h = 0.5; L = N * h
c0 = np.array(json.load(open(cj))['centre'])
x = (np.arange(N) - N / 2 + 0.5) * h
X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
rho = np.sqrt((phi**2).sum(0)); dl = 1.0 - rho
def prof(c, dr=0.5, rmax=31.0):
    r = np.sqrt((X - c[0])**2 + (Y - c[1])**2 + (Z - c[2])**2)
    cos = (X - c[0]) / np.maximum(r, 1e-9)  # axe x de la boîte (le quadrupôle est relatif à x)
    edges = np.arange(0, rmax + dr, dr); idx = np.digitize(r.ravel(), edges) - 1
    d = dl.ravel(); q = (dl * (3 * cos**2 - 1)).ravel()
    m = np.array([d[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(edges) - 1)])
    qq = np.array([q[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(edges) - 1)])
    return 0.5 * (edges[1:] + edges[:-1]), m, qq
rc, m0, q0 = prof(c0)
res = dict(N=N, h=h, centre=list(c0), r=list(rc), delta=list(m0), quad=list(q0), cF=cF)
# sensibilité au centre
for k, s in enumerate((+0.25, -0.25)):
    c = c0 + np.array([s, 0, 0]); _, m, _ = prof(c); res[f'delta_dx{"p" if s > 0 else "m"}'] = list(m)
def fit(lo, hi):
    ok = (rc >= lo) & (rc <= hi) & (m0 > 0)
    p = np.polyfit(np.log(rc[ok]), np.log(m0[ok]), 1); return dict(n=-p[0], A=float(np.exp(p[1])), lo=lo, hi=hi)
res['fit_8_16'] = fit(8, 16); res['fit_12_24'] = fit(12, 24)
d1 = np.gradient(m0, rc); res['a_pred'] = {str(d): float(cF * abs(np.interp(d, rc, d1))) for d in (8, 12, 16, 20, 24)}
res['delta_at'] = {str(d): float(np.interp(d, rc, m0)) for d in (8, 12, 16, 20, 24)}
res['quad_over_delta_at'] = {str(d): float(np.interp(d, rc, q0) / np.interp(d, rc, m0)) for d in (8, 12, 16, 20)}
# images périodiques : somme de delta(|x - R_k|) pour les 26 images voisines, interpolation sur le profil mesuré (surestime : le profil contient déjà les images)
img = np.zeros_like(dl)
for i in (-1, 0, 1):
    for j in (-1, 0, 1):
        for k in (-1, 0, 1):
            if (i, j, k) == (0, 0, 0): continue
            r = np.sqrt((X - c0[0] - i * L)**2 + (Y - c0[1] - j * L)**2 + (Z - c0[2] - k * L)**2)
            f = res['fit_12_24']; rmax = np.nanmax(rc[np.isfinite(m0)])
            img += np.where(r <= rmax, np.interp(r, rc, np.nan_to_num(m0)), f['A'] * np.maximum(r, 1e-9)**(-f['n']))   # au-dela du profil mesure : loi de puissance ajustee sur [12,24] (part237 : correction de l'estimation des images, 0 par construction avant)
r0 = np.sqrt((X - c0[0])**2 + (Y - c0[1])**2 + (Z - c0[2])**2)
res['images_frac'] = {}
for d in (12, 16, 20, 24):
    s = (r0 >= d - 0.25) & (r0 < d + 0.25); res['images_frac'][str(d)] = float(img[s].mean() / dl[s].mean())
json.dump(res, open(out, 'w'), default=float); print(json.dumps({k: res[k] for k in ('fit_8_16', 'fit_12_24', 'a_pred', 'delta_at', 'quad_over_delta_at', 'images_frac')}, indent=1, default=float))

"""part241 : porteuse A sans masse (cadrage claude_CADRAGE_20261202_lagrangien_noeud_porteuse.md), calcul HORS LIGNE sur un noeud relaxe L64 (sans dynamique).
Modele : eps(A) = A^2 (g+p) + f (E2, EV x A^2, E4 inchange, Z' fixe) ; energie de la porteuse (kappa/2)|grad a|^2, A=1+a ; statique : kappa lap(a) = 2 A (g+p-pvac) (moyenne retiree : fond neutralisant).
Usage : python3 poisson_A241.py CHAMP.npy COMP.json OUT.json [--mu 0.375 --e0 0.25 --d2 1e-3 --h 0.5]
Sorties : Q=dE/dA, Q/E, profils delta_A(r) (lineaire et Picard non lineaire) pour kappa in KAPPAS, delta_rho(r) du champ, energie d'interaction avec une sonde identique U(d) et acceleration -dU/dd/E, seuil max|a|."""
import sys, os, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, zlat
ap = argparse.ArgumentParser(); ap.add_argument('field'); ap.add_argument('comp'); ap.add_argument('out')
ap.add_argument('--mu', type=float, default=0.375); ap.add_argument('--e0', type=float, default=0.25); ap.add_argument('--d2', type=float, default=1e-3); ap.add_argument('--h', type=float, default=0.5)
ap.add_argument('--kappas', type=str, default='2,100,300,1000'); a_ = ap.parse_args()
h, mu, d2 = a_.h, a_.mu, a_.d2; cF = 1.0 / (2 * a_.e0**2)
phi = np.load(a_.field).astype(np.float64); N = phi.shape[-1]; L = N * h
comp = json.load(open(a_.comp)); c0 = np.array(comp['centre']); tot = comp['totaux']
g, f, p = [np.array(v, dtype=np.float64) for v in zlat.energy_density(jnp.asarray(phi), h, mu, cF, d2)]
pvac = mu**2 * (1.0 / (1.0 + d2) - 1.0)
E2 = h**3 * g.sum(); E4 = h**3 * f.sum(); EV = h**3 * (p - pvac).sum(); E = E2 + E4 + EV
res = dict(N=N, h=h, E2=E2, E4=E4, EV=EV, E=E, ref_comp=dict(e2=tot['e2'], e4=tot['e4'], eV=tot['eV'], e_tot=comp['E_tot']), Q=2 * (E2 + EV), Q_over_E=2 * (E2 + EV) / E)
print('E2 %.3f (ref %.3f) E4 %.3f (ref %.3f) EV %.3f (ref %.3f) E %.3f (ref %.3f)  Q/E %.4f' % (E2, tot['e2'], E4, tot['e4'], EV, tot['eV'], E, comp['E_tot'], res['Q_over_E']))
s1 = g + p - pvac                                   # source par unite de A (au premier ordre : 2 A s1)
x = (np.arange(N) - N / 2 + 0.5) * h; X, Y, Z = np.meshgrid(x, x, x, indexing='ij')
kk = 2 * np.pi * np.fft.fftfreq(N, d=h); lam = sum((2 - 2 * np.cos(k * h)) / h**2 for k in np.meshgrid(kk, kk, kk, indexing='ij')); lam[0, 0, 0] = 1.0
def solve(kappa, nonlin, it=60):
    a = np.zeros_like(s1)
    for _ in range(it if nonlin else 1):
        s = 2 * (1.0 + (a if nonlin else 0.0)) * s1; sk = np.fft.fftn(s); sk[0, 0, 0] = 0.0
        an = np.real(np.fft.ifftn(-sk / (kappa * lam)))
        if nonlin:
            if np.abs(an - a).max() < 1e-10: a = an; break
            a = 0.5 * a + 0.5 * an
        else: a = an
    return a
def prof(field, c, dr=1.0, rmax=31.0):
    r = np.sqrt((X - c[0])**2 + (Y - c[1])**2 + (Z - c[2])**2); edges = np.arange(0, rmax + dr, dr); idx = np.digitize(r.ravel(), edges) - 1; d = field.ravel()
    m = np.array([d[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(edges) - 1)]); return 0.5 * (edges[1:] + edges[:-1]), m
RS = (8, 12, 16, 20, 24)
rho = np.sqrt((phi**2).sum(0)); rc, dr_ = prof(1.0 - rho, c0)
res['delta_rho'] = {str(r): float(np.interp(r, rc, dr_)) for r in RS}
# sonde identique : U(d)= h^3 sum_x s_sonde(x - t) a(x), s_sonde = 2 s1 (premier ordre) ; correlation par FFT
S1 = np.fft.fftn(2 * s1)
res['kappa'] = {}
for kappa in [float(k) for k in a_.kappas.split(',')]:
    out = {}
    for nm, nl in (('lin', False), ('nl', True)):
        a = solve(kappa, nl); rc, am = prof(-a, c0)
        out[nm] = dict(delta_A={str(r): float(np.interp(r, rc, am)) for r in RS}, max_abs_a=float(np.abs(a).max()), frac_abs_a_gt_0p1=float((np.abs(a) > 0.1).mean()), a_min=float(a.min()))
        C = np.real(np.fft.ifftn(np.fft.fftn(a) * np.conj(S1))) * h**3          # C[t] = h^3 sum_x a(x) s_sonde(x - t)
        ix0 = int(np.argmin(np.abs(x - c0[0]))); iy0 = int(np.argmin(np.abs(x - c0[1]))); iz0 = int(np.argmin(np.abs(x - c0[2])))
        Ud = {}
        for d in range(6, 31, 2):
            n = int(round(d / h)); Ud[d] = float(C[n % N, 0, 0])
        ds = sorted(Ud); acc = {}
        for i in range(1, len(ds) - 1): acc[ds[i]] = float(-(Ud[ds[i + 1]] - Ud[ds[i - 1]]) / (ds[i + 1] - ds[i - 1]) / E)
        out[nm]['U'] = {str(d): v for d, v in Ud.items()}; out[nm]['acc_over_E'] = {str(d): v for d, v in acc.items()}
    Q = res['Q']; out['newton_acc_over_E'] = {str(d): float(Q * Q / (4 * np.pi * kappa * d * d) / E) for d in (8, 12, 16, 20, 24)}
    out['pt_source_delta'] = {str(r): float(Q / (4 * np.pi * kappa * r)) for r in RS}
    res['kappa'][str(kappa)] = out
    print('kappa %g : max|a| lin %.3f nl %.3f ; delta_A(12) lin %.4f nl %.4f ; 1/r ponctuel %.4f ; acc/E(20) lin %.2e nl %.2e newton %.2e' % (kappa, out['lin']['max_abs_a'], out['nl']['max_abs_a'], out['lin']['delta_A']['12'], out['nl']['delta_A']['12'], out['pt_source_delta']['12'], out['lin']['acc_over_E'].get('20', np.nan), out['nl']['acc_over_E'].get('20', np.nan), out['newton_acc_over_E']['20']))
print('delta_rho mesure :', res['delta_rho'])
json.dump(res, open(a_.out, 'w'), indent=1)

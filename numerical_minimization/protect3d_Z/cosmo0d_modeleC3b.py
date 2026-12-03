"""Cosmo 0D modele C3b [D] : C3 avec portee finie : gravite effective gam*N*exp(-a/lam). Usage : python3 -I cosmo0d_modeleC3b.py"""
import numpy as np, itertools, json
from scipy.integrate import solve_ivp
def run(w, k, gam, q, lam, rtol=1e-9):
    def f(t, y):
        a, E, N, W = y; E = max(E, 0.0); ad = a * np.sqrt(E); Nd = k * E / a**q
        Wd = gam * N * np.exp(-a / lam) * ad / a**2
        return [ad, -3 * w * a**2 * ad - Wd, Nd, Wd]
    ev = lambda t, y: y[1] - 1e-9; ev.terminal = True
    ev2 = lambda t, y: 1e7 - y[0]; ev2.terminal = True
    S = solve_ivp(f, [0, 2e4], [1.0, 1.0, 0.0, 0.0], events=[ev, ev2], rtol=rtol, atol=1e-13, max_step=0.02)
    a, E, N, W, t = S.y[0], S.y[1], S.y[2], S.y[3], S.t
    Ep = np.array([f(0, y)[1] for y in S.y.T]); sq = np.sqrt(np.maximum(E, 1e-30))
    add = a * E + a * Ep / (2 * sq); sg = np.sign(add)
    return dict(a_end=float(a[-1]), t_end=float(t[-1]), nch=int(np.sum(np.diff(sg[sg != 0]) != 0)), Wfrac=float(W[-1]), amax=float(a.max()))
if __name__ == '__main__':
    gams = np.logspace(-1, 3, 40); res = []
    for w, k, q, lam in itertools.product((1e-6, 1e-5, 1e-4), (0.01, 0.1, 1, 10), (0, 3), (1, 2, 4, 8, 16)):
        for g in gams:
            r = run(w, k, g, q, lam); r.update(w=w, k=k, q=q, lam=lam, gam=float(g)); res.append(r)
    json.dump(res, open('../../resultats/cosmo0d_C3b_scan.json', 'w'))
    seq = [r for r in res if r['nch'] >= 3 and r['a_end'] < 1e6]
    print(len(seq), '/', len(res), 'avec >=3 changements de signe')

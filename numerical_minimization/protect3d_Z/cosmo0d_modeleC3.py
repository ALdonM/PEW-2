"""Cosmo 0D modele C3 'barrage' [D] : N d'ondes bouclees CREE depuis le reservoir (idee de Michel 03/12 22h44).
a' = a sqrt(E) ; N' = k E / a^q ; E' = -3 w a^2 a' - gam N a'/a^2 - eps N'. Usage : PYTHONPATH=. python3 -I cosmo0d_modeleC3.py"""
import numpy as np
from scipy.integrate import solve_ivp
def run(w, k, gam, q, eps, rtol=1e-9):
    def f(t, y):
        a, E, N, W = y; E = max(E, 0.0); ad = a * np.sqrt(E); Nd = k * E / a**q
        Wd = gam * N * ad / a**2
        return [ad, -3 * w * a**2 * ad - Wd - eps * Nd, Nd, Wd]
    ev = lambda t, y: y[1] - 1e-9; ev.terminal = True
    ev2 = lambda t, y: 1e7 - y[0]; ev2.terminal = True
    S = solve_ivp(f, [0, 2e4], [1.0, 1.0, 0.0, 0.0], events=[ev, ev2], rtol=rtol, atol=1e-13, max_step=0.02, method='LSODA' if False else 'RK45')
    t, a, E, N, W = S.t, S.y[0], S.y[1], S.y[2], S.y[3]
    Ep = np.array([f(0, y)[1] for y in S.y.T]); Ec = np.maximum(E, 1e-30); sq = np.sqrt(Ec)
    add = a * sq * sq + a * Ep / (2 * sq)   # a'' = a'*sqrt(E) + a E'/(2 sqrt E) avec a'=a sqrt(E)
    sg = np.sign(add); ch = int(np.sum(np.diff(sg[sg != 0]) != 0))
    return dict(a_end=a[-1], t_end=t[-1], E_end=E[-1], nch=ch, Wfrac=W[-1], amax=a.max(), N=N[-1])
if __name__ == '__main__':
    import itertools, json, sys
    gams = np.logspace(-1, 3, 40); res = []
    for w, k, q, eps in itertools.product((1e-6, 1e-5, 1e-4), (0.01, 0.1, 1, 10), (0, 3), (0, 0.1, 1)):
        for g in gams:
            r = run(w, k, g, q, eps); r.update(w=w, k=k, q=q, eps=eps, gam=float(g)); res.append(r)
    json.dump(res, open('../../resultats/cosmo0d_C3_scan.json', 'w'))
    seq = [r for r in res if r['nch'] >= 3 and r['a_end'] < 1e6]
    print(len(seq), '/', len(res), 'avec >=3 changements de signe')

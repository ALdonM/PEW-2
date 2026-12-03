"""Cosmo 0D modele C2 [D] : comme C mais force d'interference en BOSSE g(a)=G0 x^2 exp(-x^2), x=a/a1 (idee de Michel 03/12 16h31). Usage : python3 -I cosmo0d_modeleC2.py"""
import numpy as np
from scipy.integrate import solve_ivp
def run(w, G0, a1, s=1.0, E0=1.0):
    g = lambda a: G0 * (a / a1)**2 * np.exp(-(a / a1)**2)
    def f(t, y):
        a, E = y; A = np.sqrt(max(E, 0) / E0); ad = s * a * A
        return [ad, -(3 * w * a**2 + g(a) / a**2) * ad]
    ev = lambda t, y: y[1] - 1e-9 * E0; ev.terminal = True
    S = solve_ivp(f, [0, 1e4], [1.0, E0], events=ev, rtol=1e-10, atol=1e-14, max_step=0.02)
    t, a, E = S.t, S.y[0], S.y[1]
    u = E - (3 * w * a**3 + g(a) / a) / 2; sg = np.sign(u); ch = np.where(np.diff(sg) != 0)[0]
    return a[-1], t[-1], [(round(float(t[i]), 2), round(float(a[i]), 2), '+' if sg[i + 1] > 0 else '-') for i in ch]
if __name__ == '__main__':
    import sys
    seq = []
    for w in (1e-5, 1e-4, 1e-3, 1e-2):
        for a1 in (1.5, 2.5, 4, 8):
            for G0 in (0.5, 1, 2, 4, 8, 16, 32, 64):
                am, tm, ch = run(w, G0, a1)
                if len(ch) >= 3: seq.append((w, a1, G0, round(am, 1), round(tm, 1), ch))
    print(len(seq), 'jeux avec >=3 changements de signe (+ - + -)')
    for x in seq[:25]: print(x)

"""Cosmo 0D modele C [D] : scenario de Michel (03/12). H = s A, A = sqrt(E/E0), dE/dt = -(3 w a^2 + g(a)/a^2) adot, g = M(a)/6, M(a) = Minf tanh((a/a1)^3).
Fin : E=0 -> arret net, chute libre addot = -Minf/(6 a^2) depuis le repos. Usage : python3 -I cosmo0d_modeleC.py"""
import numpy as np
from scipy.integrate import solve_ivp
def run(s, w, Minf, a1, E0=1.0):
    M = lambda a: Minf * np.tanh((a / a1)**3)
    def f(t, y):
        a, E = y; A = np.sqrt(max(E, 0) / E0); ad = s * a * A
        return [ad, -(3 * w * a**2 + M(a) / 6 / a**2) * ad]
    ev = lambda t, y: y[1] - 1e-9 * E0; ev.terminal = True
    S = solve_ivp(f, [0, 1e5], [1.0, E0], events=ev, rtol=1e-10, atol=1e-14, max_step=0.05)
    t, a, E = S.t, S.y[0], S.y[1]; amax = a[-1]; tmax = t[-1]
    A = np.sqrt(np.maximum(E, 0) / E0); ad = s * a * A
    qa = s**2 * (E / E0 - (3 * w * a**3 + M(a) / 6 / a) / (2 * E0))   # addot/a
    sg = np.sign(qa); ch = np.where(np.diff(sg) != 0)[0]
    # chute libre depuis le repos a amax
    g = Minf / 6
    ff = solve_ivp(lambda tt, y: [y[1], -g / y[0]**2], [0, 1e5], [amax, 0.0], events=lambda tt, y: y[0] - 0.1 * amax, rtol=1e-10, atol=1e-12, max_step=1.0)
    tff = ff.t[-1] if ff.t_events[0].size else np.nan; tth = np.pi / 2 * np.sqrt(3 * amax**3 / Minf) if Minf > 0 else np.nan
    return dict(amax=amax, tmax=tmax, changes=[(round(float(t[i]), 3), round(float(a[i]), 3), '+' if sg[i + 1] > 0 else '-') for i in ch], sign0=int(sg[0]), tff=tff, tth=tth)
if __name__ == '__main__':
    print('M=0 :', run(1.0, 0.002, 0.0, 3.0))
    for Minf in (0.5, 2, 5, 20, 80):
        for a1 in (2, 4):
            r = run(1.0, 0.0005, Minf, a1); print('Minf=%g a1=%g amax=%.2f tmax=%.1f ddot a/a signe0=%d changes=%s tff/tth=%.2f' % (Minf, a1, r['amax'], r['tmax'], r['sign0'], r['changes'], r['tff'] / r['tth']))

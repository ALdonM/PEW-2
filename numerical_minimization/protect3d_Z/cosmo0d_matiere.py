"""Cosmo 0D [D] : creation d'espace H_c = s A (A = A0/a), matiere M/a^3 (masses conservees ou en A^2), unites 8piG=1, s*A0=1.
a'' = -M/(6 a^2) + (sA0/a)(sA0 - a') pour masses conservees ; mode 'A2' : masse M*(A/A0)^2 = M/a^2 -> rho_m = M/a^5.
Usage : python3 -I cosmo0d_matiere.py"""
import numpy as np
from scipy.integrate import solve_ivp
def run(M, mode='cons'):
    def f(t, y):
        a, ad = y; rho = M / a**3 if mode == 'cons' else M / a**5
        return [ad, -rho * a / 6 + (1 / a) * (1 - ad)]
    ev = lambda t, y: y[1]; ev.terminal = False; ev.direction = -1
    s = solve_ivp(f, [0, 4000], [1.0, 1.0], rtol=1e-10, atol=1e-12, events=ev, max_step=1.0)
    amax = s.y_events[0][0][0] if len(s.y_events[0]) else np.nan
    return amax, s.y[0].min(), s.y[0][-1], s.t[-1]
print('mode cons : M, a_max(ad=0), a_max/(M/6), a_final(t=4000)')
rows = []
for M in (0.01, 0.1, 0.3, 1, 3, 10, 30):
    am, mn, af, tf = run(M); rows.append((M, am)); print('%6g %10.3f %8.3f %10.3f' % (M, am, am / (M / 6) if am == am else np.nan, af))
m = [(M, a) for M, a in rows if a == a and a > 1.5]
if len(m) > 2: print('exposant a_max ~ M^p, p =', np.polyfit(np.log([x[0] for x in m]), np.log([x[1] for x in m]), 1)[0])
print('mode A2 (masse ~ A^2) : M, a_max, a_final')
for M in (0.1, 1, 10, 30): am, mn, af, tf = run(M, 'A2'); print('%6g %10.3f %10.3f' % (M, am, af))

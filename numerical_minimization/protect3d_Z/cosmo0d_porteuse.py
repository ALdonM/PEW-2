"""Cosmo 0D [D] : champ complexe homogene Psi=A e^{i theta} dans un univers FRW, L=1/2(Adot^2+A^2 thdot^2)-V(A), unites 8 pi G=1.
Charge conservee a^3 A^2 thdot = Q ; H^2 = rho/3 ; A''+3H A' = A thdot^2 - V'(A). Usage : python3 -I cosmo0d_porteuse.py [lam] [th0]
Resultat (V=lam A^4, lam=0.25, A0=1) : a~t^0.5 ; A*a et thdot*a ~ O(1) (oscillent, moyenne constante) ; theta ~ t^0.5 ~ a."""
import sys, numpy as np
from scipy.integrate import solve_ivp
lam = float(sys.argv[1]) if len(sys.argv) > 1 else 0.25; th0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
V = lambda A: lam * A**4; dV = lambda A: 4 * lam * A**3; Q = th0
def f(t, y):
    A, Ad, la, th = y; a = np.exp(la); thd = Q / (a**3 * A**2); rho = 0.5 * (Ad**2 + A**2 * thd**2) + V(A); H = np.sqrt(rho / 3)
    return [Ad, A * thd**2 - dV(A) - 3 * H * Ad, H, thd]
s = solve_ivp(f, [0, 2000], [1.0, 0.0, 0.0, 0.0], rtol=1e-10, atol=1e-12, dense_output=True, max_step=0.5)
for t in (10, 30, 100, 300, 1000, 2000):
    A, Ad, la, th = s.sol(t); a = np.exp(la); thd = Q / (a**3 * A**2)
    print('t=%5g a=%8.3f A*a=%.3f thdot*a=%.3f theta=%.2f' % (t, a, A * a, thd * a, th))

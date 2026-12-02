"""Cosmo 1D [D] : phase du fond + houle. Psi(x,t) complexe, L=1/2|Psi_t|^2-1/2|grad Psi|^2/a^2-lam|Psi|^4, unites 8 pi G=1, boite periodique 1D (coordonnee comobile x, longueur L), expansion a(t) donnee par Friedmann avec la densite moyenne.
EOM : Psi'' + 3H Psi' - Psi_xx/a^2 + 4 lam |Psi|^2 Psi = 0 ; rho = <1/2|Psi'|^2 + 1/2|Psi_x|^2/a^2 + lam|Psi|^4> ; H = sqrt(rho/3).
Condition initiale : A = 1 + eps cos(kx), theta = th0 t uniforme (Psi' = i th0 A), th0 = 2 sqrt(lam) A0. Usage : python3 -I cosmo1d_houle.py L [eps] [T]
Sortie : modulation relative de A et de la cadence locale nu = Im(Psi* Psi')/|Psi|^2 en fonction de t, rapportee a la valeur initiale."""
import sys, numpy as np
from scipy.integrate import solve_ivp
L = float(sys.argv[1]); eps = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1; T = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
lam = 0.25; N = 128; x = np.arange(N) * L / N; k = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
d1 = lambda f: np.fft.ifft(1j * k * np.fft.fft(f)); d2 = lambda f: np.fft.ifft(-(k**2) * np.fft.fft(f))
A = 1 + eps * np.cos(2 * np.pi * x / L); th0 = 2 * np.sqrt(lam)
P0 = A.astype(complex); Pd0 = 1j * th0 * A * A  # rotation circulaire locale : thdot(x)=2 sqrt(lam) A(x)
def rhs(t, y):
    P = y[:N] + 1j * y[N:2 * N]; Pd = y[2 * N:3 * N] + 1j * y[3 * N:4 * N]; la = y[4 * N]; a = np.exp(la)
    rho = np.mean(0.5 * abs(Pd)**2 + 0.5 * abs(d1(P))**2 / a**2 + lam * abs(P)**4); H = np.sqrt(rho / 3)
    Pdd = -3 * H * Pd + d2(P) / a**2 - 4 * lam * abs(P)**2 * P
    return np.concatenate([Pd.real, Pd.imag, Pdd.real, Pdd.imag, [H]])
y0 = np.concatenate([P0.real, P0.imag, Pd0.real, Pd0.imag, [0.0]])
s = solve_ivp(rhs, [0, T], y0, rtol=1e-8, atol=1e-10, dense_output=True, max_step=0.2)
def mod(f): return (f.max() - f.min()) / (f.max() + f.min())
def mods(t):
    y = s.sol(t); P = y[:N] + 1j * y[N:2 * N]; Pd = y[2 * N:3 * N] + 1j * y[3 * N:4 * N]; a = np.exp(y[4 * N]); Aa = abs(P); nu = (np.conj(P) * Pd).imag / Aa**2
    return a, mod(Aa), mod(nu), nu.mean() * a, Aa.mean() * a
print('L=%g eps=%g (k=%.3f, k/H0 ~ %.2f) ; moyennes sur [t,1.3t] : t, a, modul(A), modul(nu), <nu>*a, <A>*a' % (L, eps, 2 * np.pi / L, 2 * np.pi / L / 0.5))
for t in (5, 10, 20, 50, 75):
    if 1.3 * t > T: continue
    ts = np.linspace(t, 1.3 * t, 60); M = np.array([mods(u) for u in ts]).mean(axis=0)
    print('t=%5.1f a=%7.3f modA=%.4f modNu=%.4f <nu>*a=%.3f <A>*a=%.3f' % ((t,) + tuple(M)))

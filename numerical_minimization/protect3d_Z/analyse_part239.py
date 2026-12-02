"""part239 : plateau de la masse inerte, h=0,5 et h=0,4, masse = Hcons. Usage : python analyse_part239.py ../../resultats/part239. Parties impaires (gp-gm)/2 ; g=0,02 ; v par difference centree +-1 ; a par difference seconde +-1."""
import sys, json, glob, numpy as np
R0 = sys.argv[1]; G = 0.02
def load(k):
    h = [json.loads(l) for l in open(glob.glob(f'{R0}/{k}/*_history.jsonl')[0])]
    return {o: np.array([x[o] for x in h], float) for o in ('t', 'x4', 'Px_tot', 'Fx_tot', 'Hcons', 'Etot')}
def at(t, y, t0): return float(np.interp(t0, t, y))
out = {}
for h in ('h05', 'h04'):
    p, m = load(f'{h}_gp'), load(f'{h}_gm'); t = p['t']; assert np.allclose(t, m['t'])
    dt = np.median(np.diff(t)); s = int(round(1.0 / dt))
    xo = (p['x4'] - m['x4']) / 2; Po = (p['Px_tot'] - m['Px_tot']) / 2; Fo = (p['Fx_tot'] - m['Fx_tot']) / 2; H = (p['Hcons'] + m['Hcons']) / 2
    v = np.full_like(t, np.nan); a = np.full_like(t, np.nan)
    v[s:-s] = (xo[2 * s:] - xo[:-2 * s]) / (2 * s * dt); a[s:-s] = (xo[2 * s:] - 2 * xo[s:-s] + xo[:-2 * s]) / (s * dt) ** 2
    Rr = v / (Po / H); c = -Po / (H * G * np.where(t > 0, t, np.nan)); ar = a / (Fo / H)
    k = (t >= 14) & (t <= 18); ok = np.isfinite(Rr)
    cross = np.nan
    for i in range(1, len(t)):
        if ok[i] and ok[i - 1] and Rr[i - 1] < 0.9 <= Rr[i]: cross = t[i - 1] + (0.9 - Rr[i - 1]) / (Rr[i] - Rr[i - 1]) * (t[i] - t[i - 1]); break
    i12 = np.argmin(abs(t - 12)); Rmax = np.nanmax(Rr); tmax = t[np.nanargmax(Rr)]
    out[h] = dict(xodd12=xo[i12], plateau=np.nanmean(Rr[k]), cross=cross, c12=c[i12], c20=c[-1], R20=Rr[-1], Rmax=Rmax, tmax=tmax, redesc=(Rmax - Rr[-1 - s]) / Rmax, Rlast=Rr[-1 - s],
                  ar_max_8_12=np.nanmax(ar[(t >= 8) & (t <= 12)]), dH=(H[-1] - H[0]) / H[0], dEtot=((p['Etot'][-1] - p['Etot'][0]) / p['Etot'][0], (m['Etot'][-1] - m['Etot'][0]) / m['Etot'][0]),
                  dHpm=((p['Hcons'][-1] - p['Hcons'][0]) / p['Hcons'][0], (m['Hcons'][-1] - m['Hcons'][0]) / m['Hcons'][0]), t=t, R=Rr, ar=ar, c=c, xo=xo)
    print(h, {k_: (round(v_, 5) if isinstance(v_, float) else v_) for k_, v_ in out[h].items() if k_ not in ('t', 'R', 'ar', 'c', 'xo')})
    print('   t  :', ' '.join('%5.1f' % x for x in t[s::2 * s][:12]))
    print('   R  :', ' '.join('%5.3f' % x for x in Rr[s::2 * s][:12])); print('   c  :', ' '.join('%5.3f' % x for x in c[s::2 * s][:12])); print('   a/(F/H):', ' '.join('%5.3f' % x for x in ar[s::2 * s][:12]))
A, B = out['h05'], out['h04']
print('\nPn1 x_odd(12) h05 = %.4f (ref -0,8170) ecart %.2f %%' % (A['xodd12'], 100 * (A['xodd12'] / -0.8170 - 1)))
print('Pn2 plateau h05 = %.4f ; Pn3 plateau h04 = %.4f, ecart %.2f %% ; crossings R=0,9 : %.2f / %.2f' % (A['plateau'], B['plateau'], 100 * (B['plateau'] / A['plateau'] - 1), A['cross'], B['cross']))
print('Pn4 c(12) h05 %.4f h04 %.4f ecart %.2f %%' % (A['c12'], B['c12'], 100 * (B['c12'] / A['c12'] - 1)))
print('Pn5 redescente (Rmax-R(t=19))/Rmax : h05 %.3f h04 %.3f ; Rmax %.3f (t=%.1f) / %.3f (t=%.1f)' % (A['redesc'], B['redesc'], A['Rmax'], A['tmax'], B['Rmax'], B['tmax']))
print('Pn6 max a/(F/H) sur [8,12] : %.3f / %.3f' % (A['ar_max_8_12'], B['ar_max_8_12']))
print('Pn7 dHcons : %.2e / %.2e ; dEtot : %s / %s' % (A['dH'], B['dH'], A['dEtot'], B['dEtot']))
print('Pn8 x_odd(12) h04 = %.4f ecart %.2f %%' % (B['xodd12'], 100 * (B['xodd12'] / A['xodd12'] - 1)))

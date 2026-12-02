"""part240 : frequence dominante des oscillations internes (Ek, Ekm, E2, E4, EV) apres retrait d'une tendance polynomiale (deg 3) sur t in [8,60] ; p_horloge = ln(w(1,05)/w(0,95))/ln(1,05/0,95). Usage : python analyse_part240.py ../../resultats/part240"""
import sys, json, glob, numpy as np
R = sys.argv[1]; OBS = ['EV', 'E2', 'E4', 'Ek', 'Ekm']; TAGS = {'0p95': 0.95, '1p0': 1.0, '1p05': 1.05}; VS = ['0p12', '0p06']
def load(k):
    h = [json.loads(l) for l in open(glob.glob(f'{R}/{k}/*_history.jsonl')[0])]; return {o: np.array([x[o] for x in h], float) for o in OBS + ['t', 'Hcons']}
def spec(t, y, t0=8.0, t1=60.0, nz=16384):
    m = (t >= t0) & (t <= t1); tt, yy = t[m], y[m]; c = np.polyfit(tt - tt.mean(), yy, 3); r = yy - np.polyval(c, tt - tt.mean())
    dt = np.median(np.diff(tt)); w = np.hanning(len(r)); F = np.abs(np.fft.rfft(r * w, nz)); om = 2 * np.pi * np.fft.rfftfreq(nz, dt)
    i = 1 + np.argmax(F[1:]); fl = np.median(F[1:]); return om[i], F[i] / fl, r.std()
res = {}
for ta in TAGS:
    for v in VS:
        k = f'a{ta}_v{v}'; d = load(k); t = d['t']
        for o in OBS:
            res[(ta, v, o)] = spec(t, d[o])
        H = d['Hcons']; print(k, 'Hcons derive rel %.2e' % ((H[-1] - H[0]) / H[0]), 'Ek[8,60] std %.3f' % d['Ek'][t >= 8].std())
print('\nomega_pic (rapport pic/mediane) par observable')
for v in VS:
    for o in OBS:
        print('V0ROT', v, o, ' | '.join(f"a={TAGS[ta]}: w={res[(ta, v, o)][0]:.4f} ({res[(ta, v, o)][1]:.0f}x, std {res[(ta, v, o)][2]:.3f})" for ta in TAGS))
print('\np_horloge = ln(w(1.05)/w(0.95))/ln(1.05/0.95) ; et p+ , p- (1.0 comme centre)')
for v in VS:
    for o in OBS:
        w = {ta: res[(ta, v, o)][0] for ta in TAGS}; p = np.log(w['1p05'] / w['0p95']) / np.log(1.05 / 0.95)
        print('V0ROT', v, o, 'p = %.3f  p+ = %.3f  p- = %.3f' % (p, np.log(w['1p05'] / w['1p0']) / np.log(1.05), np.log(w['1p0'] / w['0p95']) / np.log(1 / 0.95)))
print('\nnon-linearite a0=1 : w(V0ROT=0.06)/w(0.12)')
for o in OBS: print(o, '%.4f' % (res[('1p0', '0p06', o)][0] / res[('1p0', '0p12', o)][0]))
